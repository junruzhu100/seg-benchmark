"""Lexical substitution utilities for the 7 transformations
(paper, Section 2.1.2 and Appendix A.3).

The first four transformations (Synonym / Antonym / Hypernym / Hyponym) replace
a word of the middle term: replacement words are drawn from WordNet senses,
disambiguated by a BERT-based word-sense-disambiguation (WSD) model, and the
resulting sentence is passed through grammar correction (the paper uses the
gingerit tool, see the software footnote: https://gingerit.readthedocs.io).

The latter three transformations (Paraphrase / Negation / DoubleNegation) are
produced with TextFlint (paper, Appendix A.3): BackTrans for paraphrase,
ReverseNeg for negation, and DoubleDenial for double negation, again followed
by Gingerit grammar correction. Lightweight rule-based rewrites are kept as
fallbacks so the pipeline remains runnable when TextFlint is not installed.

Each function takes (sentence, target_span) and returns (new_sentence, changed).
"""
import glob
import json
import os
import tempfile

from nltk.corpus import wordnet as wn

# --- optional heavy dependencies; the pipeline degrades gracefully ---------
try:
    from bert_wsd import BertWSD          # BERT-based WSD model (Appendix A.3)
    _wsd = BertWSD()
except Exception:                          # pragma: no cover
    _wsd = None

try:
    from gingerit.gingerit import GingerIt  # grammar correction (paper footnote)
    _ginger = GingerIt()
except Exception:                          # pragma: no cover
    _ginger = None


def _disambiguate(sentence, word):
    """Return the best WordNet synset for `word` in `sentence`."""
    if _wsd is not None:
        return _wsd.disambiguate(sentence, word)
    synsets = wn.synsets(word)
    return synsets[0] if synsets else None


def _grammar_fix(sentence):
    if _ginger is not None:
        return _ginger.parse(sentence)["result"]
    return sentence


def _replace_span(sentence, span, replacement):
    return _grammar_fix(sentence.replace(span, replacement, 1)), True


def _textflint_transform(sentence, trans_name, task="SA"):
    """Apply one TextFlint transformation to `sentence` (paper, Appendix A.3:
    "we use TextFlint to transform premises to their paraphrased, negative,
    and double negative forms").

    Returns the first transformed sentence, or None when TextFlint is not
    installed or produced no valid transformation.
    """
    try:
        from textflint import Engine
    except Exception:  # pragma: no cover - textflint not installed
        return None
    with tempfile.TemporaryDirectory() as tmp:
        data_path = os.path.join(tmp, "in.json")
        cfg_path = os.path.join(tmp, "cfg.json")
        with open(data_path, "w", encoding="utf-8") as f:
            json.dump([{"x": sentence, "y": "0", "sample_id": 0}], f)
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump({"task": task, "transformation": [trans_name],
                       "out_dir": tmp}, f)
        try:
            Engine().run(data_path, cfg_path)
        except Exception:  # pragma: no cover - transformation failed
            return None
        outs = sorted(glob.glob(os.path.join(tmp, "trans_*.json")))
        if not outs:
            return None
        with open(outs[0], encoding="utf-8") as f:
            items = json.load(f)
    for item in items:
        new_sentence = (item.get("x") or "").strip()
        if new_sentence and new_sentence != sentence:
            return new_sentence
    return None


def _first_lemma_name(synset, fallback):
    try:
        return synset.lemmas()[0].name().replace("_", " ")
    except Exception:
        return fallback


def substitute_synonym(sentence, span):
    word = span.split()[-1]
    syn = _disambiguate(sentence, word)
    if not syn:
        return sentence, False
    for lemma in syn.lemmas()[1:]:
        name = lemma.name().replace("_", " ")
        if name.lower() != word.lower():
            return _replace_span(sentence, span, span.replace(word, name))
    return sentence, False


def substitute_antonym(sentence, span):
    word = span.split()[-1]
    syn = _disambiguate(sentence, word)
    if not syn:
        return sentence, False
    for lemma in syn.lemmas():
        for ant in lemma.antonyms():
            name = ant.name().replace("_", " ")
            return _replace_span(sentence, span, span.replace(word, name))
    return sentence, False


def substitute_hypernym(sentence, span):
    word = span.split()[-1]
    syn = _disambiguate(sentence, word)
    if not syn or not syn.hypernyms():
        return sentence, False
    name = _first_lemma_name(syn.hypernyms()[0], word)
    return _replace_span(sentence, span, span.replace(word, name))


def substitute_hyponym(sentence, span):
    word = span.split()[-1]
    syn = _disambiguate(sentence, word)
    if not syn or not syn.hyponyms():
        return sentence, False
    name = _first_lemma_name(syn.hyponyms()[0], word)
    return _replace_span(sentence, span, span.replace(word, name))


def paraphrase(sentence, span):
    """Structural paraphrase via TextFlint BackTrans (Appendix A.3), e.g.,
    'The temperature of the liquid' -> \"The liquid's temperature\" (Table 2).
    A rule-based possessive rewrite is used as fallback."""
    new = _textflint_transform(sentence, "BackTrans")
    if new is not None:
        return _grammar_fix(new), True
    if " of the " in span:
        head, _, tail = span.partition(" of the ")
        new_span = f"the {tail}'s {head.lower()}" if head[:1].isupper() else f"The {tail}'s {head}"
        return _replace_span(sentence, span, new_span.strip())
    return sentence, False


def insert_negation(sentence, span):
    """Insert negation via TextFlint ReverseNeg (Appendix A.3), e.g.,
    'will decrease' -> 'will not decrease' (Table 2).
    A rule-based auxiliary insertion is used as fallback."""
    new = _textflint_transform(sentence, "ReverseNeg")
    if new is not None:
        return _grammar_fix(new), True
    auxiliaries = ("will ", "would ", "can ", "could ", "is ", "are ", "was ", "were ", "does ", "do ")
    for aux in auxiliaries:
        if aux in sentence:
            return _grammar_fix(sentence.replace(aux, aux.rstrip() + " not ", 1)), True
    return sentence, False


def double_negation(sentence, span):
    """Double negation via TextFlint DoubleDenial (Appendix A.3), e.g.,
    'will decrease' -> 'will not increase' (Table 2): negation is inserted
    AND the predicate is antonymized.
    Fallback: rule-based negation + WordNet antonym substitution."""
    new = _textflint_transform(sentence, "DoubleDenial")
    if new is not None:
        return _grammar_fix(new), True
    negated, changed = insert_negation(sentence, span)
    if not changed:
        return sentence, False
    word = span.split()[-1]
    syn = _disambiguate(sentence, word)
    if syn:
        for lemma in syn.lemmas():
            for ant in lemma.antonyms():
                return _grammar_fix(negated.replace(word, ant.name().replace("_", " "), 1)), True
    return negated, True
