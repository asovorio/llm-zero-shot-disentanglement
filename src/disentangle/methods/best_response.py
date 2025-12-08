from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from ..api.openai_client import OpenAIClient
from ..prompting.loader import PromptLoader
from ..prompting.schema import parse_json_object
from ..utils.logging import setup_logger

logger = setup_logger(__name__)


def _normalize_ids(ids: List[Any]) -> List[str]:
    return [str(x) for x in ids]


def _coerce_parent_id(value: Any) -> Optional[str]:
    """
    Coerce model's response_to value into a normalized string token.
    Accepts ints/floats/strings, trims whitespace/quotes; 2.0 -> "2".
    (We will then interpret this token as a 1-based display index.)
    """
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip().strip('"').strip("'")
        # Try inty float like "2.0"
        try:
            f = float(s)
            if f.is_integer():
                return str(int(f))
        except Exception:
            pass
        return s
    if isinstance(value, (int,)):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return None


def _render_history(display_ids: List[str], authors: List[str], texts: List[str], start: int, end: int) -> str:
    """
    Render messages start..end-1 as 'DISPLAY_ID: author: text' lines.
    (Display IDs are 1..n; internal logic still uses original ids.)
    """
    lines: List[str] = []
    for j in range(start, end):
        auth = authors[j] if authors and authors[j] else "UNKNOWN"
        lines.append(f"{display_ids[j]}: {auth}: {texts[j]}")
    return "\n".join(lines)


def _build_user_prompt_for_step(
    display_ids: List[str],
    authors: List[str],
    texts: List[str],
    i: int,
    window_start: int = 0,
) -> str:
    # Matches the paper's BR structure: prior lines (limited to window), then the next line.
    parts: List[str] = []
    parts.append("Chat log (each line shows ID followed by the message text):")
    if i == 0 or window_start >= i:
        parts.append("[no prior messages]")
    else:
        parts.append(_render_history(display_ids, authors, texts, window_start, i))
    parts.append("")
    parts.append("Last message:")
    auth_i = authors[i] if authors and authors[i] else "UNKNOWN"
    parts.append(f"{display_ids[i]}: {auth_i}: {texts[i]}")
    return "\n".join(parts)


def _collapse_parents(parents: List[int]) -> List[int]:
    """
    Turn a parent array (each i points to [0..i]) into 0-based cluster labels.
    """
    n = len(parents)
    root = list(range(n))

    def find(x: int) -> int:
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    for i in range(n):
        p = parents[i]
        rp, ri = find(p), find(i)
        root[ri] = rp

    # Map roots to compact labels 0..K-1
    label_of_root: Dict[int, int] = {}
    labels = [0] * n
    next_label = 0
    for i in range(n):
        r = find(i)
        if r not in label_of_root:
            label_of_root[r] = next_label
            next_label += 1
        labels[i] = label_of_root[r]
    return labels


@dataclass
class BestResponseRunner:
    client: OpenAIClient
    prompts: PromptLoader
    dataset: str = "ubuntu_irc"
    window_size: int = 50

    def run_chunk(
        self,
        chunk_id: str,
        ids_in: List[Any],
        authors_in: Optional[List[str]],
        texts: List[str],
        is_system: Optional[List[bool]] = None,
    ) -> Dict[str, Any]:
        """
        Best-Response:
          - For each i, show prior messages within a sliding window (i-window_size .. i-1)
            and the 'Last message' (i).
          - Model returns {"response_to": "<some ID>"}.
          - Ubuntu: if message i is system, parent is self (id_i).
          - Validation: if response_to is missing/not a prior id in window, default to self.
          - Collapse parent links into conversation clusters.

        Also:
          - Use simple numeric DISPLAY IDs (1..n) in the prompt only.
          - Map model's numeric response back to an index only if that ID is visible in the window;
            otherwise default to self.
          - If the chosen parent is a system message, reroute to the nearest non-system ancestor; if none, use self.
        """
        ids = _normalize_ids(ids_in)
        n = len(ids)
        assert n == len(texts), "ids and texts length mismatch"
        authors: List[str] = (authors_in or [""] * n)
        if len(authors) != n:
            authors = (authors + [""] * n)[:n]
        if is_system is None:
            is_system = [False] * n
        assert len(is_system) == n, "is_system length mismatch"

        # System prompt per dataset
        if self.dataset.lower() == "ubuntu_irc":
            system_prompt = self.prompts.load("ubuntu_best_response.txt")

        # DISPLAY ids: 1..n (prompt only; internal logic keeps original ids)
        display_ids = [str(j + 1) for j in range(n)]

        parents: List[int] = [0] * n
        for i in range(n):
            window_start = max(0, i - self.window_size)
            # Build prompt with DISPLAY ids
            user_prompt = _build_user_prompt_for_step(display_ids, authors, texts, i, window_start=window_start)

            # Call model
            raw = self.client.chat(system=system_prompt, user=user_prompt)
            try:
                obj = parse_json_object(raw)  # strips whitespace from keys
            except Exception as e:
                logger.warning("JSON parse failed on %s #%s: %r; raw=%r", chunk_id, ids[i], e, raw)
                obj = {}

            # Extract and normalize response_to (token will typically be a number like "12")
            rt = obj.get("response_to")
            if rt is None:
                for k in list(obj.keys()):
                    if isinstance(k, str) and k.strip() == "response_to":
                        rt = obj[k]
                        break
            tok = _coerce_parent_id(rt)

            # Ubuntu rule: system (current) => self
            if self.dataset.lower() == "ubuntu_irc" and is_system[i]:
                parents[i] = i
                continue

            # Visible display IDs in the sliding window
            visible_map = {display_ids[j]: j for j in range(window_start, i)}

            # Map numeric token to DISPLAY index (within window), else self
            parent_idx = i  # default self
            if tok is not None:
                if tok == display_ids[i]:
                    parent_idx = i  # explicit self
                elif tok in visible_map:
                    parent_idx = visible_map[tok]
                else:
                    try:
                        k = int(tok)
                        candidate = k - 1
                        if window_start <= candidate < i:
                            parent_idx = candidate
                    except Exception:
                        parent_idx = i

            # Reroute if parent is system: follow its ancestor until a non-system, else self
            if parent_idx != i and is_system[parent_idx]:
                p = parent_idx
                seen = set()
                while p != parents[p] and is_system[p] and p not in seen:
                    seen.add(p)
                    p = parents[p]
                if is_system[p]:
                    parent_idx = i
                else:
                    parent_idx = p

            parents[i] = parent_idx

        labels = _collapse_parents(parents)
        return {
            "chunk_id": chunk_id,
            "clusters": labels,
            "num_conversations": len(set(labels)),
            "parents": parents,
        }
