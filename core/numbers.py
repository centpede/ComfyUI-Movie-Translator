"""Write numbers and a few English words the way they are spoken in German."""
import re

_ONES = "null ein zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn siebzehn achtzehn neunzehn".split()
_TENS = "_ _ zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig".split()
_MONTHS = "Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember"
_ORDINALS = {1: "ersten", 3: "dritten", 7: "siebten", 8: "achten"}


def number_word(n, final=True):
    if n >= 1000000:
        m, rest = divmod(n, 1000000)
        return ("eine Million" if m == 1 else number_word(m, False) + " Millionen") + (" " + number_word(rest) if rest else "")
    if n < 20:
        return "eins" if n == 1 and final else _ONES[n]
    if n < 100:
        return (number_word(n % 10, False) + "und" if n % 10 else "") + _TENS[n // 10]
    if n < 1000:
        return number_word(n // 100, False) + "hundert" + (number_word(n % 100) if n % 100 else "")
    return number_word(n // 1000, False) + "tausend" + (number_word(n % 1000) if n % 1000 else "")


def _year(n):
    return number_word(n // 100) + "hundert" + (number_word(n % 100) if n % 100 else "")


def _digits(text):
    return " ".join(number_word(int(d)) for d in text)


def _plain(m):
    d, n = m[0], int(m[0])
    if len(d) > 1 and d[0] == "0" or len(d) > 9:
        return _digits(d)
    if len(d) == 4 and 1100 <= n <= 1999:
        return _year(n)
    return number_word(n, not re.match(r"\s+[A-ZÄÖÜ]", m.string[m.end():]))


def _time(m):
    return number_word(int(m[1]), False) + " Uhr" + (" " + number_word(int(m[2])) if int(m[2]) else "")


def _ordinal(m):
    n = int(m[1])
    return _ORDINALS.get(n) or number_word(n) + ("ten" if n < 20 else "sten")


_START = r"(?<![\w.,:])"
_RULES = [
    (_START + r"\d{1,3}(?:\.\d{3})+(?=,\d{1,2}(?!\d))", lambda m: m[0].replace(".", "")),
    (_START + r"\d{1,3}(?:[.,]\d{3})+(?!\w|[.,:]\d)", lambda m: number_word(int(re.sub(r"\D", "", m[0])))),
    (_START + r"([01]?\d|2[0-3]):([0-5]\d)(?![\w:])(?:\s*Uhr)?", _time),
    (_START + r"(\d{1,2})\.(?=\s*(?:" + _MONTHS + r")\b)", _ordinal),
    (_START + r"(\d{1,6}),(\d{1,2})(?![\w:]|[.,]\d)", lambda m: number_word(int(m[1])) + " Komma " + _digits(m[2])),
    (_START + r"\d+(?![\w:]|[.,]\d)", _plain),
]


# The voice model says "Gahk" for these. This spelling sounds right, checked with real takes.
_LOANWORDS = {"Gag": "Geck", "Gags": "Gecks"}


def spoken(text):
    """1.948, 1948, 15:30, 3,5, 3. Mai, 5 %. Names such as R2D2 stay as they are."""
    text = re.sub(r"([$€£])\s?(\d[\d.,]*\d|\d)", lambda m: m[2] + {"$": " Dollar", "€": " Euro", "£": " Pfund"}[m[1]], text)
    text = re.sub(r"(?<=\d)\s?([%€$])", lambda m: {"%": " Prozent", "€": " Euro", "$": " Dollar"}[m[1]], text)
    for pattern, how in _RULES:
        text = re.sub(pattern, how, text)
    return re.sub(r"\b(?:" + "|".join(_LOANWORDS) + r")\b", lambda m: _LOANWORDS[m[0]], text)


def comparable(text):
    """For comparisons a year and an amount count as the same number."""
    names = "|".join(_ONES[11:20])
    return re.sub(rf"\b({names})hundert", lambda m: "eintausend" + _ONES[_ONES.index(m[1].lower()) - 10] + "hundert", spoken(text), flags=re.I)
