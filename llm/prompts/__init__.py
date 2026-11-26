"""llm/prompts/__init__.py"""
from llm.prompts.company_research import (
    SYSTEM_PROMPT as COMPANY_RESEARCH_SYSTEM_PROMPT,
    build_company_research_prompt,
)
from llm.prompts.cv_analysis import (
    SYSTEM_PROMPT as CV_ANALYSIS_SYSTEM_PROMPT,
    build_cv_analysis_prompt,
)
from llm.prompts.cv_optimization import (
    SYSTEM_PROMPT as CV_OPTIMIZATION_SYSTEM_PROMPT,
    build_cv_optimization_prompt,
)
from llm.prompts.jd_analysis import (
    SYSTEM_PROMPT as JD_ANALYSIS_SYSTEM_PROMPT,
    build_jd_analysis_prompt,
)

__all__ = [
    "COMPANY_RESEARCH_SYSTEM_PROMPT",
    "build_company_research_prompt",
    "JD_ANALYSIS_SYSTEM_PROMPT",
    "build_jd_analysis_prompt",
    "CV_ANALYSIS_SYSTEM_PROMPT",
    "build_cv_analysis_prompt",
    "CV_OPTIMIZATION_SYSTEM_PROMPT",
    "build_cv_optimization_prompt",
]
