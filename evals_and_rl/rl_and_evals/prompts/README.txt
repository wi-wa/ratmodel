The texts the model is shown in RL (scripts/rl_train.py reads them when a run starts; a run writes what it read to <out>/prompts.json).
{{name}} marks where the code puts something in; keep the ones you need. Newlines at the end of a file are ignored.

shell_tool.json          the shell tool's definition, shown before the user message in "shell" and "tasks" ({{timeout}} = shell_timeout)
shell_math.txt           user message of "shell" (MATH problems with the shell tool): {{problem}}, {{hint}} (the config's hint)
tasks_one_answer.txt     user message of "tasks" when the task asks for one value: {{task}} = the task's own text (made in rl/tasks.py)
tasks_three_answers.txt  ... when three tasks are bundled (levels 4-5)
tasks_change_files.txt   ... when the task is to change files (checked in the sandbox)
lwbench_free.txt         user message of "lwbench", free answer: {{passage}} (empty unless the question has an excerpt), {{question}}
lwbench_choice.txt       ... multiple choice: also {{options}} ("A. ..", one per line)
lwbench_passage.txt      the excerpt block that becomes {{passage}} (a blank line follows it): {{title}}, {{source}}, {{excerpt}}

Fixed in the code, not here: the chat frame (<tool>..</tool>, <user>..<end_of_turn>, " think <effort> <assistant><think>"),
how a tool result is shown, and the wording of each task family (rl/tasks.py).
The answer checkers look for \boxed{...}: if you change how the answer is asked for, keep the box.
