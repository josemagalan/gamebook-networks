"""Sample used by steps 8 to 11: all the works, or only those of pure choice (without the 16 that also rely on
dice, combat, points or frequent chance)."""
import sys

CHOICE_ONLY = "--choice-only" in sys.argv
FOLDER = "choice_only/" if CHOICE_ONLY else ""


def keep(row):
    return not (CHOICE_ONLY and row.beyond_choice)
