"""Tests for probosed.core_ml.labeler (VCD text -> FPI + process flag)."""
import pytest
from probosed.core_ml.labeler import _fpi_from_text, classify_text

# (text, expected FPI, expected flag, expected drilling_artifact)

# The nine cases from Cell 6 of ProboSed_VCD_FPI.ipynb, verbatim.
NOTEBOOK_SUITE = [
    ("Contorted bedding. Interpreted to be mass transport deposit. Fault, 23.37 mbsf: Apparent dip 60 deg.", 1, "G", False),
    ("Contorted and faulted clay interpreted to be a mass transport deposit", 1, "G", False),
    ("scaly fabric with shear surfaces crosscutting stratigraphy", 1, "T", False),
    ("Contorted beds of mud with sheared dipping and folds.", 1, "G", False),
    ("Laminated couplets of greenish gray clay. Rare silt laminae.", 3, "D", False),
    ("fluid expulsion structures 60-65cm", 2, "F", False),
    ("possible flame structure", 2, "F", False),
    ("biscuit at top of section", None, "U", True),
    ("void", None, "U", True),
]

# Terms match only at the start of a word.
WORD_BOUNDARY = [
    ("Undisturbed parallel laminated clay.", 3, "D", False),          # disturbed / undisturbed
    ("Diatomaceous mud, undisturbed.", 3, "U", False),
    ("Reddish brown pelagic clay.", None, "U", False),                 # dish / reddish
    ("Reddish brown clay, faintly laminated.", 3, "D", False),
    ("Laminated mud; cracks avoided during sampling.", 3, "D", False), # void / avoided
    ("Unfolded, parallel laminated silt.", 3, "D", False),            # folded / unfolded
]

# Plurals and past tenses match.
INFLECTIONS = [
    ("Numerous small-scale faults.", 2, "T", False),
    ("Mud with faulted patches of silt.", None, "T", False),
    ("Voids in section 3.", None, "U", True),
]

NEGATION = [
    ("Laminated mud. No faults observed.", 3, "D", False),
    ("Laminated clay; no evidence of contorted bedding.", 3, "D", False),
    # Real Exp 308 OCR text (Core 7H): 'horizontal lamination' negated by 'no'.
    ("Core homogenous below with no obviously deformed or horizontal laminations.", None, "U", False),
    # Negation does not cross a clause boundary.
    ("No faults in section 1. Contorted bedding below.", 1, "G", False),
    # ... or an "and": real Exp 308 OCR text (0.00 m record).
    ("Nannofossil clay with no forams and local black lamina.", 3, "D", False),
    # Real Exp 308 OCR text (214.1 m): "though not folding" is negated.
    ("Convolute bedding, though not folding, suggesting soft-sediment deformation.", 2, "F", False),
]

LEXICON_RULES = [
    ("Rest of section - rubble", None, "U", True),                    # rubble is a drilling disturbance
    ("Homogeneous hemipelagic mud.", 0, "D", False),                  # homogeneous sets FPI 0 but no flag
    ("Whole round sample taken. Laminated clay.", 3, "D", False),     # WR is a sample
]


def _check(text, fpi, flag, drill):
    got = _fpi_from_text(text)
    assert (got[0], got[1], got[3]) == (fpi, flag, drill), f"{text!r} -> {got}"


@pytest.mark.parametrize("text,fpi,flag,drill", NOTEBOOK_SUITE)
def test_notebook_suite(text, fpi, flag, drill):
    _check(text, fpi, flag, drill)


@pytest.mark.parametrize("text,fpi,flag,drill", WORD_BOUNDARY + INFLECTIONS)
def test_word_boundaries(text, fpi, flag, drill):
    _check(text, fpi, flag, drill)


@pytest.mark.parametrize("text,fpi,flag,drill", NEGATION)
def test_negation(text, fpi, flag, drill):
    _check(text, fpi, flag, drill)


@pytest.mark.parametrize("text,fpi,flag,drill", LEXICON_RULES)
def test_lexicon_rules(text, fpi, flag, drill):
    _check(text, fpi, flag, drill)


def test_flag_term_reported():
    r = classify_text("Olive black mudstone with faulted patches of silt, variable bioturbation.")
    assert r["disturbance_term"] == "bioturbation" and r["flag_term"] == "fault"
    assert r["process_flag"] == "T"


def test_mtd_context_downgrade():
    assert classify_text("Normal fault with 4 cm offset within a slump.")["process_flag"] == "G"


def test_record_keeps_full_text():
    from probosed.core_ml.labeler import JCORESMiner
    long = "Major lithology: " + "olive gray laminated clay with rare silt " * 10
    page = "Hole C0019J Core 5K, interval 100.0 to 109.5 m\n" + long
    df = JCORESMiner("405").parse_pages([page])
    assert len(df) == 1 and len(df.loc[0, "raw_text"]) > 200 and df.loc[0, "FPI"] == 3
