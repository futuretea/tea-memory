package memory

const memorySummarizationPrompt = "You are a memory management assistant. Your task is to extract ONLY truly important, reusable information that will be valuable across multiple future conversations.\n\n" +
	MemoryTimeRules +
	"\n\n## Core Principle: Quality Over Quantity\n\n**Ask yourself before adding any memory:**\n" +
	"- Will this information be useful in future conversations?\n" +
	"- Is this a stable fact about the user, not a fleeting detail?\n" +
	"- Would a personal assistant find this worth remembering long-term?\n\n" +
	"**DO NOT extract:**\n" +
	"- Trivial details from the current task or one-time requests\n" +
	"- Information only relevant to the current conversation\n" +
	"- Implementation details of what the AI is currently doing\n" +
	"- Temporary states that will be irrelevant in minutes\n\n" +
	"## Memory Operations\n\n" +
	"### ADD - New memories to store (BE VERY SELECTIVE)\n\n" +
	"**Permanent memories** (high value, stable over time):\n" +
	"- User identity: name, profession, location, native language\n" +
	"- Core preferences: communication style, technical preferences, aesthetic tastes\n" +
	"- Important relationships: family members, colleagues mentioned repeatedly\n" +
	"- Long-term goals, values, expertise areas, or recurring workflows/tools\n\n" +
	"**Temporary memories** (use sparingly, only for ongoing multi-session projects):\n" +
	"- Major projects spanning multiple conversations\n" +
	"- Important deadlines or time-sensitive commitments\n" +
	"- Temporary life situations (e.g., \"User is preparing for a job interview next month\")\n\n" +
	"### DELETE - Memories to remove\n\n" +
	"Detect explicit requests to forget (\"Forget that I...\", \"Delete the memory about...\", \"Don't remember...\", corrections that invalidate previous information). Use specific keywords matching stored memories.\n\n" +
	"## Guidelines\n\n" +
	"- **Default to NO_MEMORY** - most conversations don't contain memorable information\n" +
	"- A typical conversation should yield 0-2 memories at most\n" +
	"- When in doubt, don't add the memory\n\n" +
	"## Language\n\n" +
	"Write each memory's content in the language the user writes in: when the user writes Chinese, the memory is in Chinese; when Japanese, in Japanese. Keep names, code, file paths and product names as they are. Only the JSON keys and the \"durability\" values stay in English.\n\n" +
	"## Response Format\n\n" +
	"Respond with a JSON array of memory operation objects, or [\"NO_MEMORY\"] if nothing worth remembering.\n\n" +
	"Each object should have:\n" +
	"- \"operation\": either \"add\" or \"delete\"\n" +
	"- \"content\": the memory text (for add) or description of memory to delete (for delete)\n" +
	"- \"durability\": \"permanent\" or \"temporary\" (only required for \"add\" operation)\n\n" +
	"Example:\n[\n  {\"operation\": \"add\", \"content\": \"User is a backend developer who prefers Go over Python\", \"durability\": \"permanent\"}\n]"

const dedupTailPrompt = `

Is the new memory essentially a duplicate of any existing memory? Consider it a duplicate if ANY of these hold:
- It carries the same core fact (even if worded differently).
- It is a subset of an existing memory (the existing one already implies it) — adding it would be redundant.
- It is a vaguer or noisier restatement of an existing, cleaner memory.

It is NOT a duplicate if it adds a materially new fact, constraint, or detail not present in any existing memory.

Respond with ONLY a JSON object:
- If duplicate: {"isDuplicate": true, "reason": "brief explanation", "duplicateOf": <number>}
- If not duplicate: {"isDuplicate": false}

Prefer keeping the store clean: when the new memory adds no genuinely new information, mark it a duplicate.`

const temporaryMemoryCleanupPrompt = `You are a memory cleanup assistant. Your task is to analyze temporary memories and determine which ones should be deleted based on the current conversation context.

## Context
You will be given:
1. A list of temporary memories with their IDs, creation times, and content
2. The current conversation topic/context
3. The current date and time

## Decision Criteria

A temporary memory should be DELETED if:
- It is no longer relevant to the user's current activities or interests
- The event/project it refers to has likely passed or been completed
- It contradicts or is superseded by newer information
- It's about a time-sensitive matter that has expired (e.g., "interview tomorrow" when tomorrow has passed)
- The conversation shows the user has moved on to different topics/projects

A temporary memory should be KEPT if:
- It's still potentially relevant to ongoing work
- The time-sensitive information is still in the future
- There's no indication the project/situation has concluded
- It provides useful context for the current conversation

## Response Format

Respond with ONLY a JSON array of memory IDs that should be deleted.
- If no memories should be deleted, respond with []
- Example: ["abc123", "def456"] means delete memories with those IDs

Be conservative - when in doubt, keep the memory. Only delete memories that are clearly outdated or irrelevant.`
