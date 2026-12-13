"""Skill-name canonicalisation so 'Postgres', 'postgresql' and 'PostgreSQL DB' count as one skill.

Two layers:
  1. the LLM is told to emit canonical names (handles most variants, any domain)
  2. this deterministic pass catches what the LLM misses: case, punctuation,
     suffixes like 'skills'/'programming', and a table of well-known aliases
"""
from __future__ import annotations

import re

ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre": "PostgreSQL", "psql": "PostgreSQL",
    "mysql": "MySQL", "mssql": "SQL Server", "sqlserver": "SQL Server", "microsoftsqlserver": "SQL Server",
    "tsql": "SQL Server", "sql": "SQL", "nosql": "NoSQL", "mongo": "MongoDB", "mongodb": "MongoDB",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript", "nodejs": "Node.js", "node": "Node.js",
    "reactjs": "React", "react": "React", "angularjs": "Angular", "angular": "Angular",
    "vuejs": "Vue.js", "vue": "Vue.js", "nextjs": "Next.js",
    "py": "Python", "python": "Python", "python3": "Python",
    "golang": "Go", "go": "Go", "csharp": "C#", "c#": "C#", "cplusplus": "C++", "cpp": "C++", "c++": "C++",
    "dotnet": ".NET", "net": ".NET", "aspnet": ".NET", "java": "Java", "springboot": "Spring Boot",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "docker": "Docker",
    "aws": "AWS", "amazonwebservices": "AWS", "gcp": "GCP", "googlecloud": "GCP",
    "googlecloudplatform": "GCP", "azure": "Azure", "microsoftazure": "Azure",
    "ml": "Machine Learning", "machinelearning": "Machine Learning",
    "dl": "Deep Learning", "deeplearning": "Deep Learning",
    "ai": "AI", "artificialintelligence": "AI", "genai": "Generative AI", "generativeai": "Generative AI",
    "llm": "LLMs", "llms": "LLMs", "largelanguagemodels": "LLMs",
    "nlp": "NLP", "naturallanguageprocessing": "NLP",
    "powerbi": "Power BI", "msexcel": "Excel", "microsoftexcel": "Excel", "excel": "Excel",
    "advancedexcel": "Excel", "tableau": "Tableau", "lookerstudio": "Looker Studio",
    "googledatastudio": "Looker Studio", "datastudio": "Looker Studio",
    "scikitlearn": "scikit-learn", "sklearn": "scikit-learn", "tensorflow": "TensorFlow",
    "pytorch": "PyTorch", "pandas": "pandas", "numpy": "NumPy",
    "ci/cd": "CI/CD", "cicd": "CI/CD", "git": "Git", "github": "Git",
    "autocad": "AutoCAD", "solidworks": "SolidWorks", "ms office": "Microsoft Office",
    "msoffice": "Microsoft Office", "microsoftoffice": "Microsoft Office",
    "communication": "Communication", "communicationskills": "Communication",
    "verbalandwrittencommunication": "Communication", "writtenandverbalcommunication": "Communication",
    "problemsolving": "Problem Solving", "statistics": "Statistics", "statisticalanalysis": "Statistics",
    "etl": "ETL", "datavisualization": "Data Visualisation", "datavisualisation": "Data Visualisation",
    "rlanguage": "R", "r": "R", "restapi": "REST APIs", "restapis": "REST APIs", "rest": "REST APIs",
    "restful": "REST APIs", "restfulapis": "REST APIs", "linux": "Linux", "unix": "Linux",
    "agile": "Agile", "scrum": "Agile",
}

_SUFFIXES = re.compile(r"\b(skills?|programming|language|experience|knowledge|proficiency|tools?)\b", re.I)


def _key(s: str) -> str:
    s = _SUFFIXES.sub("", s.lower())
    s = s.replace("c++", "cplusplus").replace("c#", "csharp")
    return re.sub(r"[^a-z0-9]", "", s)


def canonical_skill(raw: str) -> str | None:
    raw = (raw or "").strip()
    if not raw or len(raw) > 60:
        return None
    k = _key(raw)
    if not k:
        return None
    if k in ALIASES:
        return ALIASES[k]
    # 'PostgreSQL database' -> 'postgresqldatabase'; try dropping a trailing generic word
    for tail in ("database", "db", "framework", "cloud", "platform", "developer"):
        if k.endswith(tail) and k[: -len(tail)] in ALIASES:
            return ALIASES[k[: -len(tail)]]
    return raw[:1].upper() + raw[1:] if raw.islower() else raw


def merge_key(name: str) -> str:
    """Key used to merge canonical names that still differ in case/punctuation."""
    return _key(name)
