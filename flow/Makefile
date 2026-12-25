# gcc with OpenMP, and Python with numpy, scipy and numba. About two minutes on two cores.

../assets/orca-dark.svg: beat.bin draw.py trace.py orca.py
	python3 draw.py beat.bin ../assets

beat.bin: flow body.txt
	./flow

body.txt: orca.py
	python3 orca.py > body.txt

flow: flow.c
	$(CC) -O3 -march=native -ffast-math -fopenmp -Wall -o flow flow.c -lm

clean:
	rm -rf flow beat.bin body.txt __pycache__

.PHONY: clean
