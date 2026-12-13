"""Pretrained Ollama reference ceiling for the plain-text benchmark protocols."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from urllib.request import Request, urlopen

from entailment_lab.entailment import RELATION_TO_PHRASE, RELATION_TO_SYMBOL, EntailmentEpisode, RelationEdge
from entailment_lab.intraverbal import IntraverbalEpisode
from entailment_lab.lrffc import LrffcEpisode
from entailment_lab.reading import ReadingEpisode
from entailment_lab.vpmts import VpmtsEpisode, VpmtsRung, VpmtsSortEpisode

DEFAULT_URL = "http://127.0.0.1:11434"
ChoiceEpisode = VpmtsEpisode | LrffcEpisode | ReadingEpisode | EntailmentEpisode
LEGEND = ", ".join(f"{symbol} ({RELATION_TO_PHRASE[key]})" for key, symbol in RELATION_TO_SYMBOL.items())


@dataclass
class OllamaClient:
    model: str
    base_url: str = DEFAULT_URL
    timeout: float = 120.0
    transport: Callable = urlopen

    def chat(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.0},
        }
        request = Request(
            f"{self.base_url.rstrip('/')}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.transport(request, timeout=self.timeout) as response:
            body = json.load(response)
        message = body.get("message") if isinstance(body, dict) else None
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("Ollama response is missing message.content")
        return message["content"].strip()


def _json_value(reply: str):
    # A single Markdown code fence still encloses an unambiguous JSON response.
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", reply, re.DOTALL | re.IGNORECASE)
    try:
        return json.loads(fenced[1] if fenced else reply)
    except ValueError:
        return None


class OllamaReferenceAgent:
    is_pretrained_reference = True

    def __init__(
        self, client: OllamaClient, *, include_premises: bool = True, train_premises: tuple[RelationEdge, ...] = ()
    ):
        self.client = client
        self.include_premises = include_premises
        self.train_premises = train_premises
        self.parse_failures = 0
        self.sort_repairs = 0

    def select_choice(self, episode: ChoiceEpisode) -> int:
        instructions = []
        if isinstance(episode, VpmtsEpisode) and episode.rung in (VpmtsRung.LEVEL_1, VpmtsRung.LEVEL_2A):
            instructions.append("Pick the identical word. A synonym is a distractor.")
        if isinstance(episode, EntailmentEpisode) and self.include_premises:
            instructions.append(f"Relation symbols: {LEGEND}")
            # Retrieve training chains using only the sample shown to the model.
            relevant = {p.chain_id for p in self.train_premises if episode.sample_word in (p.sample, p.target)}
            instructions.extend(p.to_sentence() for p in self.train_premises if p.chain_id in relevant)
        instructions.append(episode.prompt)
        instructions.extend(f"{i}. {word}" for i, word in enumerate(episode.choices, 1))
        instructions.append('Reply only with the choice word, its 1-based number, or JSON {"choice": <number>}.')
        reply = self.client.chat("\n".join(instructions))
        value = _json_value(reply)
        number = value.get("choice") if isinstance(value, dict) else value
        if type(number) is int and 1 <= number <= len(episode.choices):
            return number - 1

        answer = (value if isinstance(value, str) else reply).strip().casefold()
        choices = [word.casefold() for word in episode.choices]
        if answer in choices:
            return choices.index(answer)
        matches = [i for i, word in enumerate(choices) if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", answer)]
        if len(matches) == 1:
            return matches[0]
        self.parse_failures += 1
        return 0

    def sort_items(self, episode: VpmtsSortEpisode) -> tuple[tuple[str, ...], ...]:
        size = episode.items_per_category
        count = len(episode.shuffled_words) // size
        reply = self.client.chat(
            f'{episode.prompt}\nReturn only JSON {{"groups": [[...], ...]}}. '
            f"Use exactly {count} piles of {size} words. Use each supplied word exactly once."
        )
        value = _json_value(reply)
        raw = value.get("groups") if isinstance(value, dict) else None
        piles: list[list[str]] = [[] for _ in range(count)]
        remaining = set(episode.shuffled_words)
        if isinstance(raw, list):
            for pile, proposed in zip(piles, raw):
                if not isinstance(proposed, list):
                    continue
                for word in proposed:
                    if isinstance(word, str) and word in remaining and len(pile) < size:
                        pile.append(word)
                        remaining.remove(word)
        if raw != piles or remaining:
            self.sort_repairs += 1
        missing = iter(word for word in episode.shuffled_words if word in remaining)
        for pile in piles:
            pile.extend(next(missing) for _ in range(size - len(pile)))
        return tuple(tuple(pile) for pile in piles)

    def respond(self, episode: IntraverbalEpisode) -> str:
        if episode.response_mode == "description":
            instruction = "Describe the event cues in 1-2 plain sentences totaling 10-25 words."
        else:
            instruction = "Reply with only a concise answer of 1-5 words."
        return self.client.chat(f"{episode.prompt}\n{instruction}")
