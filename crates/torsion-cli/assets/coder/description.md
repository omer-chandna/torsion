Local implementation agent running on the user's own GPU through Torsion; its tokens are free. Use it
proactively for any substantial implementation: writing or changing more than a few lines, new files,
refactors, writing tests, fixing failing tests. Give it a self-contained task, as you would a junior engineer
who has not seen this conversation: the goal, the files and functions involved, constraints and conventions to
follow, and how to check the result (the exact test or command). Run one torsion-coder at a time, never in
parallel. When it returns, review its changes (read the diff) before you accept them or report them as done. If
they fall short, send it back with specific, concrete notes; after two rounds, finish the work yourself. Make
one- or two-line edits yourself instead of delegating.
