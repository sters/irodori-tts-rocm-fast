"""Cutting a text into sentences that Irodori-TTS can speak one by one, tags included."""

import re

# A sound tag ends in the noun of the sound and has no comma; any other [tag] sets the delivery.
_SOUND_TAG = re.compile(
    r"\b(?:breath|chuckle|exhalation|exhale|gasp|giggle|hesitation|hum|inhalation|inhale|laughing"
    r"|panting|pause|sigh|smack|sound|speech)\]$",
    re.IGNORECASE,
)
_TAG = re.compile(r"\[[^\]\n]*\]|<(/?)([A-Za-z]+)>")
_BRACKET_TAG = re.compile(r"\[[^\]\n]*\]")
_LEADING_TAGS = re.compile(r"^(?:\s*(?:\[[^\]\n]*\]|<[A-Za-z]+>))*")
# A sentence ends at 。！？!? with the closing quotes and scoped-tag closers after it, unless と or
# っ goes on (「行こう！」と言った), or at a line break.
_SENTENCE_END = re.compile(r"[。！？!?]+[」』）)\"”’]*(?:</[A-Za-z]+>)*(?![。！？!?」』）)\"”’とっ]|</)|\n+")
# <soft> and <whisper> go outside a delivery tag, the other scoped tags inside it.
_OUTER_SCOPES = {"soft", "whisper"}


def _is_delivery(tag):
    return tag.startswith("[") and ("," in tag or not _SOUND_TAG.search(tag))


def _tag_state_at(text, end):
    """The delivery tag in effect and the scoped tags open at ``end`` of ``text``."""
    delivery = None
    scopes = []
    for m in _TAG.finditer(text[:end]):
        tag, closing, name = m.group(0), m.group(1), m.group(2)
        if name is None:
            if _is_delivery(tag):
                delivery = tag
        elif closing:
            if name in scopes:
                del scopes[len(scopes) - 1 - scopes[::-1].index(name)]
        else:
            scopes.append(name)
    return delivery, scopes


def _spoken(s):
    return _TAG.sub("", s).strip() != ""


def split_speech(text):
    """Cuts ``text`` into sentences that can be spoken one by one.

    A piece after the first starts with the scoped tags still open where it begins and the
    delivery tag in effect there (unless it opens with its own, and after its own leading sounds
    and <soft>/<whisper>), and every piece closes the scoped tags open at its end, so each piece
    is delivered as it would be within the whole text. Tags alone never make a piece.
    """
    # [tags] are masked so that a "?" inside one does not end a sentence.
    masked = _BRACKET_TAG.sub(lambda m: " " * len(m.group(0)), text)
    bounds = [0, *(m.end() for m in _SENTENCE_END.finditer(masked)), len(text)]
    pieces = []
    start = 0
    for i in range(1, len(bounds)):
        end = bounds[i]
        if not _spoken(text[start:end]) and i < len(bounds) - 1:
            continue
        body = text[start:end].strip()
        if _spoken(body):
            delivery, scopes = _tag_state_at(text, start)
            at = 0
            own_delivery = False
            for m in _TAG.finditer(_LEADING_TAGS.match(body).group(0)):
                tag, name = m.group(0), m.group(2)
                if _is_delivery(tag):
                    own_delivery = True
                if own_delivery or (name is not None and name not in _OUTER_SCOPES):
                    break
                at = m.end()
            outer = "".join(f"<{s}>" for s in scopes if s in _OUTER_SCOPES)
            inner = "".join(f"<{s}>" for s in scopes if s not in _OUTER_SCOPES)
            carried = "" if own_delivery or delivery is None else delivery
            close = "".join(f"</{s}>" for s in reversed(_tag_state_at(text, end)[1]))
            pieces.append(outer + body[:at] + carried + inner + body[at:] + close)
        elif pieces:
            pieces[-1] += body
        start = end
    return pieces
