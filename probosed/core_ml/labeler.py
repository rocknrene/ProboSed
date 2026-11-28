"""
probosed.core_ml.labeler
========================
Classifies IODP visual core descriptions (VCDs) on two axes: Fabric
Preservation Index (FPI, 0-3) and process flag (T/G/D/F/U).

Matching rules (tested in tests/test_classifier.py):
  - Terms match at the start of a word, so "disturbed" does not match
    "undisturbed", "dish" does not match "reddish", "void" does not match
    "avoided". Plurals and past tenses match.
  - A term negated within its clause ("no faults observed", "no evidence of
    contorted bedding") is ignored. Negation reaches at most five words and
    stops at "and", "but", "with", so in "no forams and local black lamina"
    the lamina still counts.
  - Each record stores the words that set its FPI (disturbance_term) and its
    flag (flag_term), and the full description (raw_text), so every
    classification can be audited.

Builds the FPI (Fabric Preservation Index) + process flag lexicon used to
classify every core description, then defines one "miner" class per source
PDF format:
  - StraterMiner   reads Expedition 308 (Ursa Basin) barrel sheets
  - JCORESMiner    reads Expeditions 343/405 (Japan Trench) JCORES sheets
  - Exp386MinerV2  reads Expedition 386 (M0081) structured VCD sheets

Key design decisions:
- `_fpi_from_text()` takes the **minimum** FPI score found in a description
  (the most disrupted term present wins, since one disrupted interval is
  enough to characterize the record).
- Process flag priority order: T > G > D > F > U.
- MTD-context rule: if "mass transport", "slump", "contorted", etc. appear
  alongside a fault term, the flag is downgraded from T to G, because faults
  inside a mass-transport deposit are soft-sediment features, not tectonic
  structures.
- Drilling artifact terms (void, biscuit, flow-in, etc.) short-circuit FPI
  assignment entirely — a drilling artifact isn't a real geological fabric
  reading, so it gets FPI=None and drilling_artifact=True instead of a score.
"""

import re
from dataclasses import dataclass, asdict
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
# pdfplumber (Exp386MinerV2) and pytesseract/pdf2image (ocr_pdf) are optional
# extras, imported only when those readers are used: pip install probosed[pdf]
if TYPE_CHECKING:   # type hints only; not imported at run time
    import pdfplumber

# ── FPI Lexicon ───────────────────────────────────────────────────────────────
# Maps an observed fabric term to a Fabric Preservation Index score (0-3):
#   0 = no fabric (structureless/homogeneous)
#   1 = fabric largely destroyed (scaly, chaotic, sheared)
#   2 = fabric partially preserved (mottled, convolute, bioturbated)
#   3 = fabric fully preserved (laminated, graded, undisturbed)
FPI_LEXICON: Dict[str, int] = {
    "structureless": 0, "homogeneous": 0, "massive": 0, "fluidized": 0,
    "scaly fabric": 1, "scaly": 1, "shear surface": 1, "shear band": 1,
    "fault gouge": 1, "chaotic": 1,
    "contorted bedding": 1, "contorted": 1, "complex folding": 1,
    "folded": 1, "overturned": 1, "steeply dipping": 1,
    "ductile flow": 1, "flow structure": 1, "disrupted": 1, "disturbed": 1,
    "brittle fracture": 1, "brittle fractures": 1, "highly fractured": 1,
    "mineral filled fractures": 1, "mineral filled fracture": 1,
    "pervasive veins": 1, "abundant veins": 1,
    "fluid expulsion structures": 2, "fluid expulsion": 2,
    "flame structure": 2, "possible flame": 2,
    "dish structure": 2, "dewatering": 2,
    "inclined bedding": 2, "tilted bedding": 2, "tilted": 2,
    "wavy laminated": 2, "wavy lamination": 2,
    "convolute lamination": 2, "convolute bedding": 2, "convolute": 2,
    "mottled": 2, "bioturbated": 2, "burrowed": 2,
    "small-scale fault": 2, "small fault": 2, "minor fault": 2,
    "subtle folded": 2, "subtle fold": 2,
    "colour banding": 2, "color banding": 2, "banding": 2,
    "dipping seams": 2, "dipping seam": 2,
    "bioturbation": 2, "burrows": 2, "burrowing": 2,
    "parallel laminated": 3, "parallel lamination": 3,
    "finely laminated": 3, "laminated": 3,
    "normally graded": 3, "graded bedding": 3, "graded": 3,
    "couplets": 3, "couplet": 3,
    "horizontal lamination": 3, "undisturbed": 3,
    "subhorizontal lamina": 3, "subhorizontal laminae": 3,
    "sub horizontal lamina": 3,
    "black lamina": 3, "black laminae": 3,
    "normal grading": 3, "ash layer": 3,
    "fining upward": 3, "fining upwards": 3,
}

# ── Process Flag Lexicon ──────────────────────────────────────────────────────
# Maps the same kind of term to a process origin:
#   T = tectonic | G = gravitational | D = depositional | F = fluid escape
#   U = undetermined
PROCESS_FLAG_LEXICON: Dict[str, str] = {
    "scaly fabric": "T", "scaly": "T", "shear surface": "T", "shear band": "T",
    "fault gouge": "T", "reverse fault": "T", "normal fault": "T", "fault": "T",
    "thrust": "T", "crosscuts stratigraphy": "T", "apparent dip": "T",
    "brittle fracture": "T", "brittle fractures": "T", "highly fractured": "T",
    "mineral filled fractures": "T", "mineral filled fracture": "T",
    "pervasive veins": "T", "abundant veins": "T",
    "contorted bedding": "G", "contorted": "G", "folded": "G", "fold": "G",
    "complex folding": "G", "overturned": "G", "ductile flow": "G",
    "flow structure": "G", "chaotic": "G", "slump fold": "G", "slump": "G",
    "mud clast": "G", "recumbent fold": "G", "mass transport": "G",
    "parallel laminated": "D", "parallel lamination": "D",
    "finely laminated": "D", "laminated": "D",
    "normally graded": "D", "graded bedding": "D", "graded": "D",
    "couplets": "D", "couplet": "D",
    "bioturbated": "D", "burrowed": "D", "mottled": "D",
    "hemipelagic": "D", "turbidite": "D", "distal turbidite": "D",
    "subhorizontal lamina": "D", "subhorizontal laminae": "D",
    "sub horizontal lamina": "D",
    "black lamina": "D", "black laminae": "D",
    "normal grading": "D", "ash layer": "D",
    "fining upward": "D", "fining upwards": "D",
    "bioturbation": "D", "burrows": "D", "burrowing": "D",
    "fluid expulsion structures": "F", "fluid expulsion": "F",
    "dewatering": "F", "fluid escape": "F",
    "dish structure": "F", "dish": "F",
    "convolute lamination": "F", "convolute bedding": "F", "convolute": "F",
    "pipe": "F", "flame structure": "F",
    "disturbed": "U", "tilted": "U", "inclined": "U", "inclined bedding": "U",
    "colour banding": "U", "color banding": "U", "banding": "U",
    "dipping seams": "U", "dipping seam": "U",
}

# Terms that indicate the interval is a drilling/coring artifact rather than
# real sediment fabric. Checked first — if any of these appear, the record
# gets no FPI score at all instead of being scored on artifact language.
DRILLING_CAUSE_TERMS: List[str] = [
    "biscuit", "biscuiting", "fall-in", "fall in", "flow-in", "flow in",
    "void", "gas expansion", "gas void", "washed", "rubble",
    "coring disturbance", "drilling disturbance", "core disturbance",
]

# Words that negate a term later in the same clause.
NEGATORS: Tuple[str, ...] = ("no", "not", "without", "absence of", "absent", "lack of", "lacks", "never")
_CLAUSE_END = re.compile(r"[.;:!?\n]")
_NEG_RE = re.compile(r"(?<![a-z])(?:" + "|".join(re.escape(n) for n in NEGATORS) + r")(?![a-z])")


def _term_spans(term: str, t: str):
    """Start positions where term begins a word in lower-cased text t."""
    return [m.start() for m in re.finditer(r"(?<![a-z])" + re.escape(term), t)]


# Words that end a negation's reach ("no forams and local black lamina")
_SCOPE_BREAK = re.compile(r"(?<![a-z])(?:and|but|with|while|although|though)(?![a-z])")
# Maximum number of words between a negator and the term it negates
NEGATION_MAX_WORDS = 5


def _negated(t: str, pos: int) -> bool:
    """
    True if the term at pos is negated: a negator earlier in the same clause,
    no more than NEGATION_MAX_WORDS words before the term, with no "and",
    "but", "with" etc. in between. So "no evidence of contorted bedding" and
    "no deformed or horizontal laminations" are negated, but in "clay with no
    forams and local black lamina" the lamina is not.
    """
    # Start of the clause containing the term: just after the last
    # sentence or clause punctuation before it
    clause_start = 0
    for m in _CLAUSE_END.finditer(t, 0, pos):
        clause_start = m.end()

    # Negators between the clause start and the term
    negs = list(_NEG_RE.finditer(t, clause_start, pos))
    if not negs:
        return False

    # Text between the nearest negator and the term
    between = t[negs[-1].end():pos]

    # "and", "but", "with" etc. start a new item that the negator does not reach
    if _SCOPE_BREAK.search(between):
        return False

    # Otherwise negated if the term is close enough to the negator
    return len(re.findall(r"[a-z]+", between)) <= NEGATION_MAX_WORDS


def _has(term: str, t: str) -> bool:
    """Term occurs at a word start and at least once un-negated."""
    # Any one un-negated occurrence is enough for the term to count
    return any(not _negated(t, p) for p in _term_spans(term, t))

# Terms indicating the description is talking about a mass-transport
# deposit. Used to catch the case where "fault" appears purely because the
# MTD itself contains soft-sediment extensional structures, not because the
# site has real tectonic deformation.
MTD_CONTEXT_TERMS: List[str] = [
    "mass transport", "mass transport deposit", "mtd",
    "slump", "debris flow", "contorted", "folded",
]


def _classify(text: str) -> dict:
    """
    Core classifier. Returns a dict with FPI (int or None), process_flag,
    disturbance_term (the word that set FPI), flag_term (the word that set
    the flag), and drilling_artifact.

    Step 1: drilling-artifact language short-circuits: FPI None, flag U.
    Step 2: every FPI term present (word start, not negated); keep the
            LOWEST score (most disrupted term wins).
    Step 3: same scan for process flags, priority T > G > D > F > U.
    Step 4: MTD-context rule: a T flag inside mass-transport language
            becomes G (soft-sediment faulting, not plate-boundary tectonics).
    """
    # Case-insensitive matching throughout
    t = text.lower()

    # Step 1: drilling artifacts are not a fabric reading, so stop here
    for term in DRILLING_CAUSE_TERMS:
        if _has(term, t):
            return dict(FPI=None, process_flag="U", disturbance_term=term,
                        flag_term="", drilling_artifact=True)

    # Step 2: lowest FPI among all matching terms (longest terms checked first)
    fpi: Optional[int] = None
    fpi_term = ""
    for term, score in sorted(FPI_LEXICON.items(), key=lambda x: len(x[0]), reverse=True):
        if _has(term, t) and (fpi is None or score < fpi):
            fpi, fpi_term = score, term

    # Step 3: highest-priority process flag among all matching terms
    flag, flag_term = "U", ""
    priority = {"T": 0, "G": 1, "D": 2, "F": 3, "U": 4}
    for term, f in sorted(PROCESS_FLAG_LEXICON.items(), key=lambda x: len(x[0]), reverse=True):
        if _has(term, t) and priority[f] < priority[flag]:
            flag, flag_term = f, term

    # Step 4: faults inside mass-transport language are soft-sediment features
    if flag == "T" and any(_has(ctx, t) for ctx in MTD_CONTEXT_TERMS):
        flag = "G"

    return dict(FPI=fpi, process_flag=flag, disturbance_term=fpi_term,
                flag_term=flag_term, drilling_artifact=False)


def _fpi_from_text(text: str) -> Tuple[Optional[int], str, str, bool]:
    """(FPI or None, process flag, disturbance term, drilling artifact). Notebook-compatible."""
    r = _classify(text)
    return r["FPI"], r["process_flag"], r["disturbance_term"], r["drilling_artifact"]


def classify_text(text: str) -> dict:
    """Classify one description; returns the _classify() dict plus the text."""
    r = _classify(text)
    r["text"] = text
    return r


@dataclass
class VCDRecord:
    """One classified interval. Every miner below produces a list of these
    (or an equivalent dict with the same field names), which get combined
    into the master catalog DataFrame."""
    hole: str
    core: int
    section: int
    depth_m: float
    FPI: Optional[int] = None
    process_flag: str = "U"
    disturbance_term: str = ""
    flag_term: str = ""
    drilling_artifact: bool = False
    expedition: str = ""
    source_format: str = ""
    raw_text: str = ""
    def to_dict(self) -> dict:
        return asdict(self)


# ── JCORESMiner (Expeditions 343, 405) ───────────────────────────────────────
# Parses OCR'd JCORES page text from Expeditions 343 and 405.
class JCORESMiner:
    HEADER_RE = re.compile(
        r"Hole\s+(C0019[A-Z])\s+Core\s+(\d+[A-Z]?),"
        r"\s+interval\s+([\d.]+)\s+to\s+([\d.]+)\s*m",
        re.IGNORECASE)
    MAJOR_LITH_RE = re.compile(
        r"Major\s+lithology[:\s]+(.+?)(?=Minor\s+lithology|$)",
        re.IGNORECASE | re.DOTALL)
    MINOR_LITH_RE = re.compile(
        r"Minor\s+li[th]+ology[:\s]+(.+?)(?=\n\n|\Z)",
        re.IGNORECASE | re.DOTALL)
    GENERIC_DESC_RE = re.compile(
        r"(?:Lithologic\s+description|Sediment\s+description"
        r"|VCD\s+description|Description)\s*[:\s]+"
        r"(.+?)(?=Smear\s+slide|Sample\s+table|Structure|Colour|Color"
        r"|Bioturbation|Disturbance|$)",
        re.IGNORECASE | re.DOTALL)
    SECTION_STOP_RE = re.compile(
        r"^(Smear\s+slide|Sample\s+table|Structure[s]?|Colour|Color"
        r"|Bioturbation|Disturbance|Core\s+photo|XCT|Linescan"
        r"|Site\s+[A-Z]|Hole\s+C)",
        re.IGNORECASE)
    DEPTH_RE = re.compile(r"^([\d]{2,3}\.[\d]+)", re.MULTILINE)

    def __init__(self, expedition: str = "405"):
        self.expedition = expedition

    def _extract_description(self, text: str, header_end: int) -> str:
        """Description text for one JCORES page, from the most reliable field available."""
        # Prefer the labeled "Major lithology" / "Minor lithology" fields
        # if present, since they're the most reliable description source.
        desc_parts = []
        major = self.MAJOR_LITH_RE.search(text)
        if major:
            desc_parts.append(major.group(1).strip())
        minor = self.MINOR_LITH_RE.search(text)
        if minor:
            desc_parts.append(minor.group(1).strip())
        if desc_parts:
            return self._clean_ocr(' '.join(desc_parts))
        # Fall back to a generic "Description:" field.
        gd = self.GENERIC_DESC_RE.search(text)
        if gd:
            return self._clean_ocr(gd.group(1))
        # Last resort: collect body-looking lines after the header until a
        # known section-stop label or the next hole header appears.
        post_header = text[header_end:]
        fallback_lines = []
        for line in post_header.split('\n'):
            s = line.strip()
            if self.SECTION_STOP_RE.match(s):
                break
            if self.HEADER_RE.search(s):
                break
            if re.search(r'[a-z]{4,}', s) and len(s) > 8:
                fallback_lines.append(s)
        if fallback_lines:
            return self._clean_ocr(' '.join(fallback_lines))
        return ""

    @staticmethod
    def _clean_ocr(text: str) -> str:
        # Drop lines that are mostly non-alphabetic (numbers, page furniture)
        # and keep only lines that look like real sentences.
        clean = []
        for line in text.split('\n'):
            if re.search(r'[a-z]{3,}', line):
                clean.append(line.strip())
        return ' '.join(clean)

    def parse_pages(self, pages: List[str]) -> pd.DataFrame:
        """Classify every page (one OCR text string each); returns one row per record."""
        records: List[VCDRecord] = []
        for text in pages:
            records.extend(self._parse_page(text))
        return pd.DataFrame([r.to_dict() for r in records])

    def _parse_page(self, text: str) -> List[VCDRecord]:
        """Records for one page: a page-level record plus depth-tagged sub-observations."""
        records = []
        # Pages without a core header (title pages, figures) carry no description
        header = self.HEADER_RE.search(text)
        if not header:
            return records
        # Hole, core number and depth range from the page header
        hole      = header.group(1)
        core      = int(re.search(r'\d+', header.group(2)).group())
        depth_top = float(header.group(3))
        depth_bot = float(header.group(4))
        # One record for the whole page-level description, at the top depth.
        description = self._extract_description(text, header.end())
        if not description.strip():
            return records
        fpi, flag, term, drill = _fpi_from_text(description)
        records.append(VCDRecord(
            hole=hole, core=core, section=0, depth_m=depth_top,
            FPI=fpi, process_flag=flag, disturbance_term=term,
            flag_term=_classify(description)['flag_term'],
            drilling_artifact=drill, expedition=self.expedition,
            source_format="C0019J", raw_text=description))
        # Additional records for any depth-tagged sub-observations within
        # the page's depth range (e.g. "43.66 mbsf: small-scale faults").
        for m in self.DEPTH_RE.finditer(text):
            sub_depth = float(m.group(1))
            if not (depth_top <= sub_depth <= depth_bot):
                continue
            line_start = text.rfind('\n', 0, m.start()) + 1
            line_end   = text.find('\n', m.end())
            line_text  = text[line_start:line_end].strip()
            if re.search(r'[a-z]{4,}', line_text):
                fpi2, flag2, term2, drill2 = _fpi_from_text(line_text)
                if fpi2 is not None or drill2:
                    records.append(VCDRecord(
                        hole=hole, core=core, section=0, depth_m=sub_depth,
                        FPI=fpi2, process_flag=flag2, disturbance_term=term2,
                        drilling_artifact=drill2, expedition=self.expedition,
                        source_format="C0019J", raw_text=line_text))
        return records


# ── StraterMiner (Expedition 308) ────────────────────────────────────────────
# Parses OCR'd barrel-sheet page text from Expedition 308.
class StraterMiner:
    HEADER_RE = re.compile(
        r"Site\s+(U\d+)\s+Hole\s+([A-Z])\s+Core\s+(\d+)[A-Z]?"
        r"\s+Cored\s+([\d.]+)[-–]([\d.]+)\s*mbsf", re.IGNORECASE)
    DEPTH_ANNOT_RE = re.compile(
        r"([\d.]+)(?:[-–])([\d.]+)\s*mbsf[:\s]+(.+?)(?=\n|\d+\.\d+\s*mbsf|$)",
        re.IGNORECASE | re.DOTALL)
    POINT_ANNOT_RE = re.compile(
        r"([\d.]+)\s*mbsf[:\s]+(.+?)(?=\n|$)", re.IGNORECASE)

    def __init__(self, expedition: str = "308"):
        self.expedition = expedition

    def parse_pages(self, pages: List[str]) -> pd.DataFrame:
        """Classify every page (one OCR text string each); returns one row per record."""
        records: List[VCDRecord] = []
        for text in pages:
            records.extend(self._parse_page(text))
        return pd.DataFrame([r.to_dict() for r in records])

    def _parse_page(self, text: str) -> List[VCDRecord]:
        """Records for one page: a page-level record plus depth-tagged sub-observations."""
        records = []
        # Pages without a core header (title pages, figures) carry no description
        header = self.HEADER_RE.search(text)
        if not header:
            return records
        # Hole, core number and top depth from the page header
        hole      = header.group(2).upper()
        core      = int(header.group(3))
        depth_top = float(header.group(4))
        # Keep only lines that look like real description text — drop
        # all-caps labels and known page-furniture lines.
        desc_lines = [
            line.strip() for line in text.split('\n')
            if len(line.strip()) >= 5
            and not re.match(r'^[A-Z]{4,}$', line.strip())
            and not re.match(r'^(Proc\.|Site U|Core Photo)', line.strip())
            and re.search(r'[a-z]{3,}', line)
        ]
        description = ' '.join(desc_lines)
        # One page-level record at the core's top depth
        fpi, flag, term, drill = _fpi_from_text(description)
        records.append(VCDRecord(
            hole=hole, core=core, section=0, depth_m=depth_top,
            FPI=fpi, process_flag=flag, disturbance_term=term,
            flag_term=_classify(description)['flag_term'],
            drilling_artifact=drill, expedition=self.expedition,
            source_format="Strater308", raw_text=description))
        # Depth-range annotations, e.g. "23.10-23.40 mbsf: contorted bedding".
        for m in self.DEPTH_ANNOT_RE.finditer(description):
            sub_depth = float(m.group(1))
            sub_text  = m.group(3).strip()
            fpi2, flag2, term2, drill2 = _fpi_from_text(sub_text)
            if fpi2 is not None or drill2:
                records.append(VCDRecord(
                    hole=hole, core=core, section=0, depth_m=sub_depth,
                    FPI=fpi2, process_flag=flag2, disturbance_term=term2,
                    drilling_artifact=drill2, expedition=self.expedition,
                    source_format="Strater308", raw_text=sub_text))
        # Single-point depth annotations, e.g. "43.66 mbsf: small faults".
        for m in self.POINT_ANNOT_RE.finditer(description):
            pt_depth = float(m.group(1))
            pt_text  = m.group(2).strip()
            fpi3, flag3, term3, drill3 = _fpi_from_text(pt_text)
            if fpi3 is not None or drill3:
                records.append(VCDRecord(
                    hole=hole, core=core, section=0, depth_m=pt_depth,
                    FPI=fpi3, process_flag=flag3, disturbance_term=term3,
                    drilling_artifact=drill3, expedition=self.expedition,
                    source_format="Strater308", raw_text=pt_text))
        return records


# ── Exp386MinerV2 (Expedition 386, Site M0081) ───────────────────────────────
# M0081's VCD PDFs are born-digital (they have a real, selectable text
# layer), so this miner reads that text layer directly with pdfplumber
# instead of rasterizing the page and running OCR on it. Reading the real
# text layer avoids the OCR errors that come from the page's rotated column
# headers, and lets this miner reuse the exact same FPI_LEXICON /
# PROCESS_FLAG_LEXICON / _fpi_from_text() as every other expedition.

# Page furniture to strip out before classification: static column headers,
# section labels, and layout captions that repeat on every page and are not
# part of the actual "Additional Observations" free text.
STATIC_TERMS_RE = re.compile(
    r'^(Site M0081|Visual core descriptions|Curated core|Core section|'
    r'XCT image|Void \(|Linescan|Smear slides|Tephra VCD|Close up|'
    r'Parallel laminated|Wavy laminated|Convolute|Chaotic|Graded|'
    r'Top contact|Base contact|Coring disturbance|Bioturbation|'
    r'Iron monosulfide|Accessories|Other sed|Additional|Observations|'
    r'Clay|Silty sand|Very fine|Medium sand|Fine sand|\d+ of \d+|'
    r'\(stretched\)|\(midpoint\)|VCD grain|estimate|Sedimentary|'
    r'structures)', re.IGNORECASE)

# Munsell soil-color codes (e.g. "7.5Y 4/2") — these belong to the Color
# column, not the free-text notes, so they're stripped out separately.
MUNSELL_RE = re.compile(r'^\d?\.?\d*Y[R]?\s*\d/\d$', re.IGNORECASE)

# One or two-letter structure symbols (V, WR, Mc, etc.) and bare row/depth
# numbers — table furniture, not descriptive text.
SHORTCODE_RE = re.compile(r'^[A-Za-z]{1,2}$|^\d+$|^\d\s\d\s\d')


def extract_clean_observations(page: "pdfplumber.page.Page") -> str:
    """
    Pulls the real "Additional Observations" free text off one M0081 VCD
    page using the PDF's own text layer.

    Step 1: filter the page to "upright" characters only. Several column
            headers on this page layout (Bioturbation intensity, Iron
            monosulfide abundance, the depth axis label, etc.) are printed
            rotated 90 or 270 degrees. pdfplumber flags each character's
            orientation individually, so this filter removes every rotated
            header in one step without needing to pattern-match garbled
            text.
    Step 2: pull the plain text out of what's left.
    Step 3: drop any remaining static header/label lines, Munsell color
            codes, and short table-furniture codes.
    Step 4: whatever survives is genuine descriptive text — join it into
            one string for the FPI classifier.
    """
    # Step 1: keep only upright characters (drops the rotated column headers)
    filtered = page.filter(
        lambda obj: obj.get('object_type') != 'char' or obj.get('upright', True)
    )

    # Step 2: plain text of what remains
    text = filtered.extract_text(layout=False) or ''

    # Step 3: drop page furniture line by line
    kept = []
    for line in text.split('\n'):
        s = line.strip()
        if not s:
            continue
        if STATIC_TERMS_RE.match(s) or MUNSELL_RE.match(s) or SHORTCODE_RE.match(s):
            continue
        # keep lines that contain at least one real word
        if re.search(r'[a-z]{3,}', s):
            kept.append(s)

    # Step 4: one string for the classifier
    return ' '.join(kept)


# ── Coring disturbance glyph decoding ────────────────────────────────────────
# The "Coring disturbance" column (Bowed / Crack(s) / Flow-in / Oxidation /
# Slurry / Soupy) is drawn using a small embedded icon font rather than
# plain text or simple line-art. Each icon corresponds to one Latin letter
# code in that font. All five letter codes that occur in the M0081 VCD
# sheets have been visually confirmed against the source symbol key.
CORING_DISTURBANCE_FONT = 'AEIKJH+MSPDisturbance20220504'
CORING_DISTURBANCE_XBAND = (443, 462)  # x-coordinate range of this column
CORING_DISTURBANCE_MAP = {
    'a': 'Bowed',
    'b': 'Crack(s)',
    'd': 'Slurry (water loss)',
    'f': 'Soupy (water retained)',
    'h': 'Oxidation',
}


def decode_coring_disturbance(page: "pdfplumber.page.Page") -> Optional[str]:
    """
    Reads the Coring disturbance column glyph for this page, if any.
    Returns None if no glyph is present on this page, or
    'unconfirmed_symbol:<letter>' for any letter not yet in
    CORING_DISTURBANCE_MAP — kept as a safety net so a future unmapped
    glyph shows up visibly in the catalog instead of being silently
    dropped or silently guessed.
    """
    # Horizontal band of the Coring disturbance column on the page
    lo, hi = CORING_DISTURBANCE_XBAND

    # The first glyph from the symbol font inside that band is the code
    for c in page.chars:
        if c['fontname'] == CORING_DISTURBANCE_FONT and lo <= c['x0'] <= hi:
            letter = c['text']
            # Known letters map to a label; unknown letters are reported, not guessed
            return CORING_DISTURBANCE_MAP.get(letter, f'unconfirmed_symbol:{letter}')

    # No glyph on this page
    return None


class Exp386MinerV2:
    """
    Reads Expedition 386 (Site M0081) VCD PDFs directly from their text
    layer via pdfplumber — no OCR involved. Produces one record per VCD
    page, classified from the real "Additional Observations" free text plus
    the decoded Coring disturbance glyph.
    """

    # The large "M0081A"-style hole-letter title printed on each page is
    # drawn as vector outlines, not as selectable text, so it never appears
    # in the text layer and can't be matched with a regex. Hole identity is
    # instead derived from the "N of M" page-sequence counter, which IS
    # real text and resets to "1 of M" at the start of every new hole.
    OF_RE = re.compile(r'(\d+)\s+of\s+(\d+)')
    HOLE_ORDER = ['A', 'B', 'C', 'D', 'E', 'F']

    # Total cored length per hole, used to linearly interpolate a depth
    # estimate from each page's position within its hole (page_n /
    # page_total * hole length). This is an estimate, not a read of the
    # actual depth axis printed on the page — adequate for a page-level
    # FPI catalog, but not precise enough to align against depth-resolved
    # geophysical logs.
    HOLE_LENGTH_M: Dict[str, float] = {
        'M0081A': 1.21, 'M0081B': 19.89, 'M0081C': 1.07,
        'M0081D': 35.57, 'M0081E': 1.07, 'M0081F': 37.74,
    }

    def __init__(self, expedition: str = "386"):
        self.expedition = expedition

    def parse_pdf(self, pdf_path) -> pd.DataFrame:
        """
        Opens the PDF directly (no OCR step) and walks every page.

        For each page:
          1. Skip composite-plots pages — only "Visual core descriptions"
             pages carry the observation table.
          2. Read the "N of M" counter and advance the hole cursor whenever
             N resets to 1, assigning the current hole from HOLE_ORDER.
          3. Estimate depth from page position within the hole.
          4. Extract the real "Additional Observations" text and run it
             through the shared _fpi_from_text() classifier.
          5. Decode the Coring disturbance glyph, if present.
          6. Record the result — FPI stays None (not defaulted to
             anything) whenever there's no fabric-disruption language in
             the extracted text.
        """
        import pdfplumber  # optional extra: pip install probosed[pdf]
        records = []
        hole_cursor = -1  # advances to 0 (='A') on the first "1 of N" page
        with pdfplumber.open(str(pdf_path)) as pdf:
            for page_idx, page in enumerate(pdf.pages):
                raw = page.extract_text() or ''
                if 'Visual core descriptions' not in raw:
                    continue
                m = self.OF_RE.search(raw)
                if not m:
                    continue
                page_n, page_total = int(m.group(1)), int(m.group(2))
                if page_n == 1:
                    hole_cursor += 1
                if hole_cursor >= len(self.HOLE_ORDER):
                    break  # more holes than expected — stop rather than mislabel
                hole = f"M0081{self.HOLE_ORDER[hole_cursor]}"
                total_len = self.HOLE_LENGTH_M.get(hole, 1.0)
                depth_m = (round(total_len * (page_n - 1) / (page_total - 1), 3)
                           if page_total > 1 else 0.0)

                obs_text = extract_clean_observations(page)
                coring_disturbance = decode_coring_disturbance(page)

                if obs_text and len(obs_text) > 5:
                    fpi, flag, term, drill = _fpi_from_text(obs_text)
                    flag_term = _classify(obs_text)['flag_term']
                else:
                    fpi, flag, term, drill = None, 'U', '', False
                    flag_term = ''

                records.append(dict(
                    hole=hole, core=0, section=None,
                    page_num=page_idx + 1,
                    depth_m=depth_m,
                    FPI=fpi, process_flag=flag, disturbance_term=term,
                    flag_term=flag_term, drilling_artifact=drill,
                    coring_disturbance=coring_disturbance,
                    expedition=self.expedition,
                    source_format="Exp386VCD_textlayer",
                    extraction_method="text_layer" if obs_text else "unclassified",
                    raw_text=obs_text,
                ))
        return pd.DataFrame(records)


# ── fpi_to_deformation_catalog ────────────────────────────────────────────────
# Takes the combined catalog and adds
# the human-readable facies code, deformation class label, and theta value
# used downstream by the slope-stability notebooks.
def fpi_to_deformation_catalog(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add facies_code (e.g. "1G"), deformation_class (readable label) and
    theta (failure threshold, clip(2 FPI / 3, 0, 2)) columns to a catalog.
    Records without an FPI (drilling artifacts) get "?<flag>", "drilling
    artifact" and NaN.
    """
    df = df.copy()

    # Readable labels for each FPI score and process flag
    fpi_label  = {0:'structureless', 1:'fabric destroyed',
                  2:'partially preserved', 3:'intact'}
    flag_label = {'T':'tectonic', 'G':'gravitational', 'D':'depositional',
                  'F':'fluid escape', 'U':'undetermined'}
    # Facies code: FPI digit followed by the process flag
    def _code(row):
        fpi  = row.get('FPI')
        flag = row.get('process_flag', 'U')
        return f"?{flag}" if (fpi is None or (isinstance(fpi, float) and np.isnan(fpi))) else f"{int(fpi)}{flag}"
    # Deformation class: readable FPI label and flag name
    def _class(row):
        fpi  = row.get('FPI')
        flag = row.get('process_flag', 'U')
        if fpi is None or (isinstance(fpi, float) and np.isnan(fpi)):
            return 'drilling artifact'
        return f"{fpi_label.get(int(fpi),'?')} — {flag_label.get(flag, flag)}"
    # Failure threshold used by the slope model
    def _theta(row):
        fpi = row.get('FPI')
        if fpi is None or (isinstance(fpi, float) and np.isnan(fpi)):
            return float('nan')
        return round(max(0.0, min(2.0, int(fpi) * 2.0 / 3.0)), 4)
    # Apply all three row by row
    df['facies_code']       = df.apply(_code,  axis=1)
    df['deformation_class'] = df.apply(_class, axis=1)
    df['theta']             = df.apply(_theta, axis=1)
    return df


# ── OCR helpers (Expeditions 308, 405) ────────────────────────────────────────
def ocr_pdf(pdf_path, dpi: int = 300, lang: str = "eng", psm: int = 6) -> List[str]:
    """Rasterize a PDF and run tesseract; one text string per page.
    Needs the optional extra: pip install probosed[pdf] (and tesseract/poppler)."""
    # Optional dependencies, imported only when OCR is used
    import pytesseract
    from pdf2image import convert_from_path
    from PIL import ImageFilter

    # Rasterize every page of the PDF
    pages = convert_from_path(str(pdf_path), dpi=dpi)

    # Grayscale and sharpen each page, then OCR it with the chosen layout mode
    cfg = f"--psm {psm} --oem 3"
    return [pytesseract.image_to_string(p.convert("L").filter(ImageFilter.SHARPEN),
                                        lang=lang, config=cfg) for p in pages]


def ocr_pdf_cached(pdf_path, cache_dir, **kwargs) -> List[str]:
    """ocr_pdf() with a text cache (pages joined by a <<<PAGE>>> line), as in the notebook."""
    from pathlib import Path
    pdf_path, cache_dir = Path(pdf_path), Path(cache_dir)

    # One cache file per PDF, named after it
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / (pdf_path.stem + "_ocr.txt")

    # Reuse cached text when present (OCR takes ~10-30 s per page)
    if cache.exists():
        return cache.read_text(encoding="utf-8").split("\n<<<PAGE>>>\n")

    # Otherwise run OCR and save the pages for next time
    texts = ocr_pdf(pdf_path, **kwargs)
    cache.write_text("\n<<<PAGE>>>\n".join(texts), encoding="utf-8")
    return texts
