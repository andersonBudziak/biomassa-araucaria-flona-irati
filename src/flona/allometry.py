"""Equações alométricas usadas no inventário da FLONA (DAP em cm, biomassa em kg por árvore).

As equações foram lidas das fórmulas das planilhas originais:
- geral (``DADOS ATT1.xlsx``, todas as espécies): B = 79,443 − 12,13·DAP + 0,655·DAP²
- araucária (``Araucária.xlsx``): B = 444,4587 − 46,0833·DAP + 1,6158·DAP² − 0,0065·DAP³

São polinômios ajustados localmente, válidos só no intervalo de DAP do inventário (10 a ~160 cm).
A equação geral tem mínimo perto de DAP = 9,3 cm e não usa altura nem densidade da madeira.
"""
from __future__ import annotations

import numpy as np

EQUATIONS = {
    "geral": (79.443, -12.13, 0.655, 0.0),
    "araucaria": (444.4587, -46.0833, 1.6158, -0.0065),
}
DAP_RANGE_CM = (10.0, 160.0)


def biomass_kg(dap_cm, equation: str = "geral") -> np.ndarray:
    a, b, c, d = EQUATIONS[equation]
    dap = np.asarray(dap_cm, dtype=float)
    return a + b * dap + c * dap**2 + d * dap**3


def biomass_scheme(dap_cm, genus, scheme: str = "geral") -> np.ndarray:
    """``geral``: uma equação para todas as espécies (reproduz o pipeline em R).
    ``por_grupo``: equação da Araucária para o gênero Araucaria e geral para as demais."""
    dap = np.asarray(dap_cm, dtype=float)
    out = biomass_kg(dap, "geral")
    if scheme == "por_grupo":
        is_arau = np.asarray(genus, dtype=object) == "Araucaria"
        out = np.where(is_arau, biomass_kg(dap, "araucaria"), out)
    elif scheme != "geral":
        raise ValueError(f"esquema desconhecido: {scheme}")
    return out
