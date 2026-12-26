# Code for *Design of Experiments in Python*

An Introduction for Engineers and Scientists: ANOVA, Factorial Designs, Orthogonal Arrays, Taguchi Methods, and Response Surface Methodology

All the code from *Design of Experiments in Python* by Paul Escudo (Time & Compound Lab).

## Get the code

- Click the green **Code** button, then **Download ZIP**.
- Or with git: `git clone https://github.com/time-compound-lab/doe-python-en.git`

## Run it

Requirements: Python 3.12 or later with numpy and scipy (pip install numpy scipy). The check in Chapter 2 also uses pandas and statsmodels, and Appendix D uses pandas and openpyxl

Example:

```
python3 ch07.py
python3 answers/ans07.py
```

## Layout

`doe.py` collects the tools built in the book: the ANOVA table `anova`, the search for an assignment `assign`, the table that names its suspects `report`, the number of replicates `need`, the run sheet `sheet`, the summit of a surface `summit` and `rim`, and the arrays L4, L8, L16, L9, and L18. `ch01.py` to `ch13.py` hold the code of each chapter. With `doe.py` in the same folder, each one runs on its own. `answers/` holds the answers to the exercises (Appendix A). Each file runs the code of its chapter silently and goes on from there.

## License

MIT. Copy it, change it, use it.
