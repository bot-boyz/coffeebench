"""Grinder setting -> microns.

Grinder curves derived from Onyx Coffee Lab's grind size calculator (https://onyxcoffeelab.com). grinders.json
keeps only what this module uses from it: each grinder's fitted curve and, for `useIndex` grinders, the
setting names it indexes. Uses Onyx's own fitted curve, microns = a * exp(b * (step - offset)), where step is the
numeric setting or, for `useIndex` grinders, the setting's position in the measured list.
The raw per-setting averages are noisy (not even monotonic), so the fit is the better estimate.

Measured curves disagree with how people use the grinders: on recipes that list settings for
several grinders (Onyx archive pages, Fellow Drops), the "same" grind converts to different
microns per grinder. So every result is scaled to the Fellow Ode Gen 2 scale by ODE_EQUIV, the
median Ode/grinder ratio over those paired recipes (IQRs within about ±5%; 56–264 pairs each).
"""

import json
import math
import re
from pathlib import Path

import numpy as np

ODE_EQUIV = {"fellow-opus": 0.783, "mahl-EK43": 0.904, "baratza-encore": 0.996, "baratza-vario": 0.981,
             "comandante-c40": 0.921}  # 1zkultra: no paired recipes yet, left at 1

GRINDERS = {g["id"]: g for g in json.loads((Path(__file__).parent / "grinders.json").read_text())}

# Patterns are checked in order against the lowercased grinder name.
ALIASES = [
    (r"ode.*(gen\.? ?2|gen ?ii|g2)|ode 2", "fellow-ode-gen2"),
    (r"opus", "fellow-opus"),
    (r"comandante|c40", "comandante-c40"),
    (r"k[- ]?ultra", "1zkultra"),
    (r"encore", "baratza-encore"),
    (r"ek ?43", "mahl-EK43"),
    (r"vario", "baratza-vario"),
    (r"ode.*(gen ?1|gen\.? ?i\b|original)", "fellow-ode-gen1"),
    (r"ode.*ssp|ssp.*ode", "fellow-ode-ssp"),
    (r"timemore.*\bs3\b", "timemore-s3"),
]

# Grinders Onyx doesn't measure, fitted directly on the Ode Gen 2 scale: microns = a * exp(b * setting),
# least squares in log space against the median converted setting of other grinders on the same recipe
# (residual SD in log, n pairs). Dial readings are taken as written, as in the fit. A bare "Fellow Ode"
# names no generation and stays unconverted.
FITTED = {"fellow-ode-gen1": (471.4, 0.0849),  # 0.050, 278 (Fellow Drops)
          "fellow-ode-ssp": (392.7, 0.0870),   # 0.046, 311 (Fellow Drops)
          "timemore-s3": (435.5, 0.0953)}      # 0.033, 7, settings 4.5-6 (written 45-60)


def grinder_id(name: str) -> str | None:
    name = name.lower()
    return next((gid for pat, gid in ALIASES if re.search(pat, name)), None)


def parse_setting(setting: str) -> float | None:
    """'26 clicks' -> 26, '4.2' -> 4.2, '2-1/3' / '2 1/3' / '2⅓' -> 2.333."""
    setting = setting.replace("⅓", "-1/3").replace("⅔", "-2/3")
    if m := re.search(r"(\d+)\s*[- ]\s*(\d)/(\d)", setting):
        return int(m[1]) + int(m[2]) / int(m[3])
    m = re.search(r"\d+(\.\d+)?", setting)
    return float(m.group()) if m else None


def to_microns(grinder: str, setting: str) -> float | None:
    """Estimated mean particle size, or None if the grinder or setting isn't covered.
    A range like '3 - 4' gives the mean of both ends."""
    if m := re.fullmatch(r"\s*~?([\d.]+)\s*[-–〜~～]\s*([\d.]+)\s*(clicks?)?\s*(\(.*\))?\s*", setting or ""):
        ends = [to_microns(grinder, m[1]), to_microns(grinder, m[2])]
        return round(sum(ends) / 2) if None not in ends else None
    gid = grinder_id(grinder)
    x = parse_setting(setting or "")
    if not gid or x is None:
        return None
    if gid in FITTED:
        if gid == "timemore-s3" and x > 20:
            x /= 10
        a, b = FITTED[gid]
        return round(a * math.exp(b * x))
    if gid == "1zkultra":  # Onyx's steps are clicks: 'r.n.c' is rotation.number.click, '7.5' is numbers
        if m := re.search(r"(\d)\.(\d)\.(\d)", setting):
            x = int(m[1]) * 100 + int(m[2]) * 10 + int(m[3])
        elif x < 20:
            x *= 10
    g = GRINDERS[gid]
    if gid == "fellow-ode-gen2" and not re.search(r"[/⅓⅔]", setting):  # dial labels thirds as .1/.2
        whole, frac = divmod(round(x * 10), 10)
        x = whole + {0: 0, 1: 1 / 3, 2: 2 / 3}.get(frac, frac / 10)
    r = g["regression"]
    if r.get("useIndex"):
        names = [float(s) for s in g["stops"]]
        if not names[0] <= x <= names[-1]:
            return None
        x = float(np.interp(x, names, range(len(names))))
    return round(r["a"] * math.exp(r["b"] * (x - r.get("stepOffset", 0))) * ODE_EQUIV.get(gid, 1.0))


# Each recipe uses one reference grinder, in this order, instead of averaging across grinders.
PRIORITY = ["fellow-ode-gen2", "fellow-opus", "comandante-c40", "1zkultra", "mahl-EK43", "baratza-encore", "baratza-vario",
            "fellow-ode-gen1", "fellow-ode-ssp", "timemore-s3"]


def grind_microns(settings: list[tuple[str, str]]) -> float | None:
    """Micron estimate from the highest-priority covered grinder in a recipe."""
    for gid in PRIORITY:
        for g, s in settings:
            if grinder_id(g) == gid and (v := to_microns(g, s)) is not None:
                return v
    return None


if __name__ == "__main__":
    for grinder, setting in [("Comandante C40", "26 clicks"), ("Fellow Ode Gen 2", "4"), ("Ode Gen 2 burrs", "4.2"),
                             ("Fellow Opus", "5.5"), ("1Zpresso K-Ultra", "80"), ("Baratza Encore", "15"),
                             ("Mahlkönig EK43", "10"), ("Ode Gen 2", "4-2/3"), ("Ode Gen 2 Burrs", "3 - 4"),
                             ("Opus", "4 - 6 (inner ring at 0)"), ("Ode + SSP", "4"), ("Fellow Ode", "4"), ("Timemore C3", "15")]:
        print(f"{grinder:20} {setting:26} -> {to_microns(grinder, setting)}")
    print("Fellow multi-grinder line ->", grind_microns([("Ode + SSP", "4-5"), ("Ode Gen 2", "3-4"), ("Opus", "4-5 (inner ring at 0)")]))


# Grind words -> microns (Ode Gen 2 scale): median target microns of recipes that give both the words and a
# convertible setting (n per band in comments). "fine" (n=16, median 584) is noisy and pooled with
# medium-fine; the two extremes have no pairs and are priors. Weak labels for training only: never a
# bench target, which must come from a stated setting or microns.
BANDS = {"very fine": 450, "fine": 566, "medium-fine": 566, "medium": 611, "medium-coarse": 695,
         "coarse": 723, "very coarse": 800}  # n: 1, 16+87, 87, 114, 149, 28, 0


def band(description: str | None) -> str | None:
    t = (description or "").lower().replace("–", "-").replace("_", "-")
    if re.search(r"extra[- ]?fine|very fine|espresso|powder|flour", t):
        return "very fine"
    if re.search(r"extra[- ]?coarse|very coarse|french press|cold brew", t):
        return "very coarse"
    if re.search(r"(medium|med)[- ]*(to[- ])?fine|fine[- ]*(to[- ])?medium|table salt|sugar|granulated", t):
        return "medium-fine"
    if re.search(r"(medium|med)[- ]*(to[- ])?coarse|coarse[- ]*(to[- ])?medium|sea salt|kosher", t):
        return "medium-coarse"
    return next((b for b in ("fine", "coarse", "medium") if b in t), None)


def band_microns(description: str | None) -> float | None:
    return BANDS.get(band(description))

