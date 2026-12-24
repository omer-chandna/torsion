## Delegating to torsion-coder

A `torsion-coder` subagent runs on a local model on this machine through Torsion; its tokens cost nothing. When it
is available:

- Hand it every substantial piece of implementation: more than a few lines, new files, refactors, tests, fixing
  failing tests. Make one- or two-line edits yourself.
- Write the task as you would for an engineer who has not seen this conversation: the goal, the files and
  functions involved, the conventions and constraints to follow, and the exact command that checks the result.
- Run one torsion-coder at a time, never several in parallel.
- When it returns, read its diff before you accept the work or tell the user it is done. If it falls short, send
  it back with specific notes. After two rounds, finish the work yourself.
