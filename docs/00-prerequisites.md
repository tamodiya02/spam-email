# Prerequisites — for absolute beginners

If you've never used a terminal, Python, or `pip` before, start here. Once
you finish this page you'll be ready for [Getting started](02-getting-started.md).

If you already know what a virtualenv is, skip to
[Getting started](02-getting-started.md) instead.

## What is a terminal?

A **terminal** (also called a *command line* or *shell*) is a program that
lets you type commands instead of clicking. It looks like an old-school
black window with a blinking cursor.

| Operating system | Where to find it |
|---|---|
| **Linux / WSL** | Search "Terminal" in your app menu, or press `Ctrl+Alt+T`. |
| **macOS** | Press `Cmd+Space`, type "Terminal", press Enter. |
| **Windows** | Search "Windows Terminal" in the Start menu. (For this project, Windows users should install **WSL** — Windows Subsystem for Linux — and run everything inside the Linux terminal.) |

The thing this project shows in fenced blocks like

```bash
python src/train.py
```

is one terminal command. You type it (without the `python` prompt symbol) and
press Enter.

## A few terminal basics

- `pwd` — "print working directory" — tells you where you are.
- `ls` — list files in the current directory.
- `cd folder-name` — change into a folder.
- `cd ..` — go up one folder.
- `Tab` — auto-complete file/folder names (saves typing).
- `Ctrl+C` — stop whatever's running.
- `↑` / `↓` — recall previous commands.

If a command says it can't find something, you're probably in the wrong
directory. Use `pwd` to check, then `cd` to the project root (the folder
that contains `data/`, `src/`, etc.).

## What is Python?

**Python** is the programming language this project is written in. To run
the scripts, you need a Python interpreter installed. Most Linux and macOS
machines already have it; Windows users should install Python from
[python.org](https://www.python.org/downloads/) or use WSL.

Check whether you have it:

```bash
python3 --version
```

You should see something like `Python 3.12.3`. If you see `Python 3.10` or
newer, you're fine. If you get "command not found", install Python first.

## What is pip?

**pip** is Python's package installer. When you type:

```bash
pip install pandas
```

pip downloads the `pandas` library from the internet and adds it to your
Python so your scripts can `import pandas`.

For this project we install four libraries: `numpy`, `pandas`,
`matplotlib`, and `flask`. The Naive Bayes algorithm itself is hand-coded
— no scikit-learn or other ML library — but numpy provides the array
storage that makes scoring fast and pandas streamlines the data pipeline.

## What is a virtualenv?

A **virtualenv** (virtual environment) is just an isolated copy of Python
in a folder. It exists so libraries you install for one project don't
interfere with libraries from another project, or break your system Python.

Two ways to create one:

**Option A — virtualenvwrapper** (what this project's docs assume):

```bash
mkvirtualenv spam-email      # one-time
workon spam-email            # whenever you start a new terminal
```

**Option B — built-in venv** (zero install):

```bash
python3 -m venv .venv        # one-time, creates a .venv folder in the project
source .venv/bin/activate    # whenever you start a new terminal
```

After activation, your terminal prompt usually changes to show
`(spam-email)` or `(.venv)` on the left. That's how you know you're inside
the venv. To leave: type `deactivate`.

## What is git?

**git** is a tool for tracking versions of files. You only need it to
**clone** the project (download a copy):

```bash
git clone <project-url> spam-email
cd spam-email
```

If you don't have git, you can also download the project as a ZIP from its
hosting page and unzip it.

## What is a code editor?

You don't *need* to edit any code to run this project — just the terminal.
But if you want to peek at how things work, a code editor with syntax
highlighting helps. Free options:

- **VS Code** — most popular, beginner-friendly. (https://code.visualstudio.com)
- **Sublime Text** — fast and lightweight.
- Any text editor in a pinch (TextEdit, Notepad, gedit).

## File extensions you'll see

| Extension | What it is |
|---|---|
| `.py` | Python source file. Plain text. |
| `.csv` | Comma-Separated Values — a spreadsheet without the formatting. |
| `.pkl` | "Pickle" — a binary file Python uses to save objects (here: trained model). |
| `.png` | An image file (the evaluation plots). |
| `.md` | Markdown — formatted text. The docs you're reading right now. |
| `.json` | JSON — a structured-data text file. |

## When something fails

1. **Read the error message.** The bottom-most line is usually the most
   useful — it'll say things like "ModuleNotFoundError: No module named
   'pandas'" (you forgot `pip install`) or "FileNotFoundError"
   (you're in the wrong folder).

2. **Check your working directory.** Most of this project's commands assume
   you're in the project root (the folder with `src/` inside).

3. **Check your virtualenv.** If your prompt doesn't show `(spam-email)`,
   you forgot `workon spam-email`.

4. **Re-read the relevant part of [Getting started](02-getting-started.md)
   and [the troubleshooting section](02-getting-started.md#troubleshooting).**

5. **Ask for help.** Copy the *full* error message (not a summary) and
   paste it into a search engine, ChatGPT, or a forum. Include "Python"
   and the package name in your search.

## Where to go next

You're ready: [Getting started](02-getting-started.md).
