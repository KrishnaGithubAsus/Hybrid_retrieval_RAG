"""
metadata_filter.py
------------------
Step 5: Structured Metadata Filtering (Pre-Filtering vs. Post-Filtering).

Real job search always mixes unstructured semantic/keyword queries with hard
structured constraints:
  - Location (e.g., "New York", "Austin")
  - Work mode (remote=True / False)
  - Minimum target salary (job.salary_max >= min_salary)
  - Experience bounds (min_experience <= job.experience_years <= max_experience)
  - Required skills (every listed skill present in job.skills or text)

Key Production / Interview Insight:
  - Post-filtering (retrieve top-K -> drop non-matching) suffers from *top-K
    collapse*: you may return only 0 or 1 results even though valid matches
    existed at ranks #6-#15, AND you waste Cross-Encoder compute on docs
    you will throw away.
  - Pre-filtering restricts candidate scoring to the allowed subset FIRST,
    preserving full top-K recall and cutting Stage-2 reranking latency.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Set

from talentgraph_rag.data.jobs_dataset import JobPosting


@dataclass
class MetadataFilter:
    """Structured constraints applied to JobPosting metadata."""

    locations: Optional[List[str]] = None
    remote_only: Optional[bool] = None
    min_salary: Optional[int] = None        # Matches if job.salary_max >= min_salary
    max_experience: Optional[int] = None    # Matches if job.experience_years <= max_experience
    min_experience: Optional[int] = None    # Matches if job.experience_years >= min_experience
    required_skills: List[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        """Returns True when no constraints are active."""
        return (
            not self.locations
            and self.remote_only is None
            and self.min_salary is None
            and self.max_experience is None
            and self.min_experience is None
            and not self.required_skills
        )

    def describe(self) -> str:
        """Human-readable summary of active filter constraints."""
        parts: List[str] = []
        if self.locations:
            parts.append(f"location in {self.locations}")
        if self.remote_only is True:
            parts.append("remote=True")
        elif self.remote_only is False:
            parts.append("remote=False (on-site/hybrid)")
        if self.min_salary is not None:
            parts.append(f"salary_max >= ${self.min_salary:,}")
        if self.min_experience is not None:
            parts.append(f"exp >= {self.min_experience}y")
        if self.max_experience is not None:
            parts.append(f"exp <= {self.max_experience}y")
        if self.required_skills:
            parts.append(f"skills include {self.required_skills}")
        return " AND ".join(parts) if parts else "No filters (all jobs)"


def matches_filter(job: JobPosting, flt: Optional[MetadataFilter]) -> bool:
    """Returns True if a JobPosting satisfies every active constraint in `flt`."""
    if flt is None or flt.is_empty():
        return True

    if flt.locations:
        loc_lower = job.location.lower()
        if not any(target.lower() in loc_lower for target in flt.locations):
            return False

    if flt.remote_only is not None and job.remote != flt.remote_only:
        return False

    if flt.min_salary is not None and job.salary_max < flt.min_salary:
        return False

    if flt.max_experience is not None and job.experience_years > flt.max_experience:
        return False

    if flt.min_experience is not None and job.experience_years < flt.min_experience:
        return False

    if flt.required_skills:
        job_skill_tokens = {s.lower() for s in job.skills}
        doc_lower = job.to_document_text().lower()
        for req in flt.required_skills:
            req_lower = req.lower()
            if req_lower not in job_skill_tokens and req_lower not in doc_lower:
                return False

    return True


def filter_jobs(jobs: List[JobPosting], flt: Optional[MetadataFilter]) -> List[JobPosting]:
    """Returns the subset of jobs matching `flt`."""
    return [job for job in jobs if matches_filter(job, flt)]


def allowed_ids_for_filter(
    jobs: List[JobPosting], flt: Optional[MetadataFilter]
) -> Optional[Set[str]]:
    """
    Returns None when no filter is active (fast unfiltered path), or the set
    of matching job_ids for pre-filtering.
    """
    if flt is None or flt.is_empty():
        return None
    return {job.job_id for job in jobs if matches_filter(job, flt)}
