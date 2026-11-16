"""Lexical substitution utilities for the 7 transformations
(paper, Section 2.1.2 and Appendix A.3).

Replacement words are drawn from WordNet senses, disambiguated by a
BERT-based word-sense-disambiguation (WSD) model, and the resulting sentence
is passed through grammar correction (the paper uses the gingerit tool,
see the software footnote: https://gingerit.readthedocs.io).

Each function takes (sentence, target_span) and returns (new_sentence, changed).
"""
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
    """Structural paraphrase, e.g., 'The temperature of the liquid' ->
    \"The liquid's temperature\" (paper, Table 2)."""
    if " of the " in span:
        head, _, tail = span.partition(" of the ")
        new_span = f"the {tail}'s {head.lower()}" if head[:1].isupper() else f"The {tail}'s {head}"
        return _replace_span(sentence, span, new_span.strip())
    return sentence, False


def insert_negation(sentence, span):
    """Insert 'not', e.g., 'will decrease' -> 'will not decrease' (Table 2)."""
    auxiliaries = ("will ", "would ", "can ", "could ", "is ", "are ", "was ", "were ", "does ", "do ")
    for aux in auxiliaries:
        if aux in sentence:
            return _grammar_fix(sentence.replace(aux, aux.rstrip() + " not ", 1)), True
    return sentence, False


def double_negation(sentence, span):
    """Double negation, e.g., 'will decrease' -> 'will not increase'
    (Table 2): negation is inserted AND the predicate is antonymized."""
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
