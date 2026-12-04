# Agent Boundaries & Scope Guardrails (`cms-tutor`)

## Strict Scope Isolation
When operating on or within the `cms-tutor` skill:
- **Write Boundary**: Confine all file creation, editing, and tutorial output strictly to `skills/cms-tutor/` (`agents/`, `assets/`, `tutorials/`).
- **Forbidden Skill Traversal**:
  - Do NOT read, list, grep, or load other `SKILL.md` files or sibling skill directories under `skills/` (e.g., `skills/SKILL.md`, `skills/cms-kmw`, `skills/rag-chroma`, `skills/dft-qe-*`).
  - Reading repository `docs/` is permitted only when domain reference data is needed.
- **Self-Contained Specifications**:
  - Rely on `SKILL.md`, `AGENTS.md`, `agents/tutorial-agent.md`, `agents/verify-agent.md`, and `assets/tutorial-template.org`.

## Tutorial & Output Guardrails
- **Initial Instantiation (Header-Only Skeleton)**:
  - When asked to create or start a tutorial, ONLY copy `assets/tutorial-template.org` to `skills/cms-tutor/tutorials/<topic_slug>.org` and update the top-level Org metadata headers (`#+TITLE`, `#+AUTHOR`, `#+DATE`, `#+DESCRIPTION`, `#+KEYWORDS`) with the topic and software package(s).
  - Leave all section bodies empty (except `* Instruction`) for interactive `gptel` (`C-c g`) co-creation.
- **Section-Scoped Generation**:
  - When generating content interactively inside an Org file, populate **only** the section under the cursor unless explicitly asked otherwise.
- **Target Directory**:
  - ALWAYS write tutorials directly into `skills/cms-tutor/tutorials/<topic_slug>.org`.
  - NEVER create a `tutorials/` directory at the repository root or create symlinks.
- **Pedagogical & Environment Integrity**:
  - `tutorial-agent` MUST keep `* Action` stubbed (`# TODO`) without copy-paste solutions, and use a distinct canonical system in `* Examples` when a target system is specified.
  - `verify-agent` MUST honor the requested difficulty tier in Solve/Guide mode (strictly zero code in Hard mode) and enforce environment hygiene (minimal packages, no baked proprietary binaries/`POTCAR`s/secrets).
