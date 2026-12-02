"""Propose groups of regions that are probably images / pieces of ONE source, from their names.

A *group* makes the pipeline fit the regions as one component and add an inverse-variance-combined spectrum
(see ``combine_groups``), and it makes the redshift consistency check treat them as one plane.  A wrong group
merges unrelated spectra, so this module only PROPOSES: the GUI asks you to confirm each proposal and the
headless pipeline applies them only when ``auto_group_regions`` is on.

Evidence, strongest first (a region joins at most one proposal):

1. ``tag``   -- the same DS9 ``tag={...}`` on several regions.
2. ``label`` -- the same ``text={...}`` label on several regions (e.g. four regions all called ``arc1``).
3. ``stem``  -- labels that differ only by a separated or lettered suffix:
   ``arc1_a / arc1_b``, ``A-1 / A-2``, ``arc1a / arc1b``, or a bare ``arc1`` next to ``arc1_2``.

Deliberately NOT grouped: ``src1`` / ``src2`` or ``A1`` / ``A2`` (a bare trailing number usually numbers
*different* objects), deflectors, regions that already have a group, and auto-named ``region_N`` regions.
"""
from __future__ import annotations

import re
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

GENERIC_TAGS = {"source", "background", "include", "exclude", "ruler", "point", "text", "circle", "ellipse",
                "box", "annulus", "polygon", "region"}
_AUTO_NAME = re.compile(r"^region_\d+$", re.I)
# "<stem><separator><short suffix>"  or  "<stem ending in a digit><one letter>"
_SEP_SUFFIX = re.compile(r"^(?P<stem>.+?)[\s_\-.:]+(?:[A-Za-z]|\d{1,2}|im(?:g|age)?\d*|comp\d*|knot\d*|clump\d*)$", re.I)
_LETTER_SUFFIX = re.compile(r"^(?P<stem>.*\d)(?P<s>[A-Za-z])$")

CONFIDENCE = {"tag": "high", "label": "high", "stem": "medium"}
REASON = {"tag": "share the DS9 tag", "label": "have the same label", "stem": "have names that differ only by a suffix"}


@dataclass
class GroupProposal:
    name: str                       # proposed group label
    indices: List[int]              # positions in the list that was analysed
    members: List[str]              # their ids
    kind: str                       # "tag" | "label" | "stem"
    accepted: bool = True           # preset by the GUI dialog

    @property
    def confidence(self) -> str:
        return CONFIDENCE[self.kind]

    @property
    def reason(self) -> str:
        return f"{len(self.members)} regions {REASON[self.kind]} '{self.name}'"


def _clean(name: str) -> str:
    return re.sub(r"\s+", " ", (name or "").strip())


def _group_name(stem: str) -> str:
    """A tidy group label: no stray separators, no spaces."""
    return re.sub(r"[\s]+", "_", stem.strip(" _-.:")) or stem


def name_stem(name: str) -> str:
    """The name with a trailing separated / lettered suffix removed ('arc1_b' -> 'arc1'); unchanged if none."""
    n = _clean(name)
    m = _SEP_SUFFIX.match(n)
    if m:
        return _clean(m.group("stem"))
    m = _LETTER_SUFFIX.match(n)
    if m:
        return m.group("stem")
    return n


def detect_groups(apertures: Sequence, skip_grouped: bool = True) -> List[GroupProposal]:
    """Proposals for ``apertures`` (objects with ``id, role, group`` and optionally ``src_name, tags``).

    Members are indices into ``apertures`` so the caller can apply them to rows it built from the same list."""
    cand: List[int] = []
    for i, ap in enumerate(apertures):
        if getattr(ap, "role", "source") == "deflector":
            continue
        if skip_grouped and getattr(ap, "group", ""):
            continue
        name = _clean(getattr(ap, "src_name", "") or ap.id)
        if not name or _AUTO_NAME.match(name):
            continue
        cand.append(i)

    taken: set = set()
    out: List[GroupProposal] = []

    def emit(kind: str, name: str, idx: List[int]) -> None:
        idx = [i for i in idx if i not in taken]
        if len(idx) < 2:
            return
        taken.update(idx)
        out.append(GroupProposal(_group_name(name), idx, [apertures[i].id for i in idx], kind))

    # 1. shared DS9 tags
    by_tag: "OrderedDict[str, List[int]]" = OrderedDict()
    disp: Dict[str, str] = {}
    for i in cand:
        for t in getattr(apertures[i], "tags", ()) or ():
            k = _clean(t).casefold()
            if k and k not in GENERIC_TAGS:
                by_tag.setdefault(k, []).append(i); disp.setdefault(k, _clean(t))
    for k, idx in by_tag.items():
        emit("tag", disp[k], idx)

    # 2. identical labels
    by_lab: "OrderedDict[str, List[int]]" = OrderedDict()
    for i in cand:
        by_lab.setdefault(_clean(getattr(apertures[i], "src_name", "") or apertures[i].id).casefold(), []).append(i)
    # ids that came from de-duplicating one label ('arc1', 'arc1_2', 'arc1_3') are caught by the stem rule below
    for k, idx in by_lab.items():
        if len(idx) > 1 and all(getattr(apertures[i], "src_name", "") for i in idx):
            emit("label", _clean(apertures[idx[0]].src_name), idx)

    # 3. common stem
    by_stem: "OrderedDict[str, List[int]]" = OrderedDict()
    shown: Dict[str, List[str]] = {}
    for i in cand:
        if i in taken:
            continue
        nm = _clean(getattr(apertures[i], "src_name", "") or apertures[i].id)
        st = name_stem(nm)
        by_stem.setdefault(st.casefold(), []).append(i)
        shown.setdefault(st.casefold(), []).append(st)
    for k, idx in by_stem.items():
        # need at least one genuinely suffixed name, otherwise these are just identical bare names
        suffixed = [i for i in idx if name_stem(_clean(getattr(apertures[i], "src_name", "") or apertures[i].id)).casefold()
                    != _clean(getattr(apertures[i], "src_name", "") or apertures[i].id).casefold()]
        if suffixed:
            emit("stem", Counter(shown[k]).most_common(1)[0][0], idx)
    return out


def apply_groups(rows: Sequence[dict], proposals: Sequence[GroupProposal]) -> int:
    """Write each accepted proposal's name into the ``group`` of its member rows (indices must match).
    Returns the number of rows changed."""
    n = 0
    for p in proposals:
        if not p.accepted:
            continue
        for i in p.indices:
            if rows[i].get("group") != p.name:
                rows[i]["group"] = p.name; n += 1
    return n
