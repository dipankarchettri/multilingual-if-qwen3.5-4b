"""Shared helpers: build constraint text and verify responses with the vendored Marco/IFEval checkers.

Importing eval/score.py applies the scorer patches (flat imports, punkt_tab, seeded langdetect),
so training data is verified with exactly the code that scores the benchmark.
"""
import contextlib
import io
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import score  # noqa: E402,F401  (patches)
import evaluation_main as em  # noqa: E402
import instructions_registry  # noqa: E402

# langdetect profiles (what response_language can verify); yo, kk, ms are missing
LANGDETECT = {"af", "ar", "bg", "bn", "ca", "cs", "cy", "da", "de", "el", "en", "es", "et", "fa", "fi", "fr", "gu",
              "he", "hi", "hr", "hu", "id", "it", "ja", "kn", "ko", "lt", "lv", "mk", "ml", "mr", "ne", "nl", "no",
              "pa", "pl", "pt", "ro", "ru", "sk", "sl", "so", "sq", "sv", "sw", "ta", "te", "th", "tl", "tr", "uk",
              "ur", "vi", "zh-cn", "zh-tw"}


def describe(iid, kwargs):
    """English constraint text exactly as the checker would phrase it."""
    inst = instructions_registry.INSTRUCTION_DICT[iid](iid)
    return inst.build_description(**kwargs)


def verify(key, prompt, response, ids, kwargs):
    """Strict check of every instruction. Returns (all_ok, [ok per instruction])."""
    ex = em.InputExample(key=key, instruction_id_list=list(ids), prompt=prompt, kwargs=list(kwargs))
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        random.seed(key)
        out = em.test_instruction_following_strict(ex, {prompt: response})
    return out.follow_all_instructions, list(out.follow_instruction_list)
