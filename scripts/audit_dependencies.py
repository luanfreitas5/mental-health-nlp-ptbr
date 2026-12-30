"""Roda o pip-audit com a lista única de CVEs ignoradas do ``pyproject.toml``.

``make security`` e o CI chamam este script,
para que a lista não seja repetida em ``--ignore-vuln`` no Makefile e nos workflows.

Formato no ``pyproject.toml``::

    [tool.pip-audit-ignore]
    "GHSA-xxxx" = { reason = "sem correção; não alcançável (#123)", review_by = 2027-03-01 }

Os argumentos da linha de comando são repassados ao ``pip-audit``.
"""

import logging
import subprocess
import sys
from datetime import date
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

logger = logging.getLogger(__name__)

PYPROJECT = Path("pyproject.toml")


def build_ignore_args(config: dict, today: date) -> list[str]:
    """Valida a lista de ignores e monta os argumentos ``--ignore-vuln``.

    Parameters
    ----------
    config : dict
        Conteúdo do ``pyproject.toml`` já interpretado.
    today : date
        Data usada para verificar se a revisão venceu.

    Returns
    -------
    list[str]
        Argumentos ``["--ignore-vuln", ID, ...]``.

    Raises
    ------
    ValueError
        Se algum item não tiver ``reason`` e ``review_by`` ou estiver vencido.

    Examples
    --------
    >>> build_ignore_args({}, date(2027, 1, 1))
    []
    """
    args: list[str] = []
    errors: list[str] = []
    for vuln_id, entry in config.get("tool", {}).get("pip-audit-ignore", {}).items():
        fields = entry if isinstance(entry, dict) else {}
        reason = str(fields.get("reason", "")).strip()
        review_by = fields.get("review_by")
        if not reason or not isinstance(review_by, date):
            errors.append(f"{vuln_id}: exige reason e review_by (data AAAA-MM-DD, sem aspas)")
        elif review_by < today:
            errors.append(f"{vuln_id}: revisão vencida em {review_by}")
        else:
            args += ["--ignore-vuln", vuln_id]
    if errors:
        raise ValueError("Ignores inválidos: " + "; ".join(errors))
    return args


def run_audit(extra_args: list[str]) -> int:
    """Executa o ``pip-audit`` e devolve o código de saída.

    Parameters
    ----------
    extra_args : list[str]
        Argumentos repassados ao ``pip-audit``.

    Returns
    -------
    int
        Código de saída do ``pip-audit``, ou 1 se a lista de ignores for inválida.
    """
    config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    try:
        ignore_args = build_ignore_args(config, date.today())
    except ValueError as error:
        logger.error("%s", error)  # noqa: TRY400
        return 1
    command = [sys.executable, "-m", "pip_audit", *extra_args, *ignore_args]
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(run_audit(sys.argv[1:]))
