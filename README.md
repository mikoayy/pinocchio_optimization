# Pinocchio & optimization

Na bazie [pkicki/pinocchio_optimization](https://github.com/pkicki/pinocchio_optimization).

## Środowisko

Docker z ROS Humble, Pinocchio, SciPy i pybullet:

```bash
./build.sh
./run.sh
```

`run.sh` montuje repozytorium w `/lab` i udostępnia ekran (X11) dla pybullet. Skrypty uruchamia się w kontenerze z katalogu `/lab`.

## Zadania

| Zadanie | Uruchomienie |
|---|---|
| 1. Klasa `Robot`: kinematyka prosta, jakobian, dynamika prosta i odwrotna, kinematyka odwrotna | `python3 robot_play.py` (klasa w `robot.py`) |
| 2. `scipy.optimize.minimize` (SLSQP) z ograniczeniami | `python3 optimization.py` |
| 3.1. Najkrótsza łamana z 20 odcinków omijająca 3 koliste przeszkody | `python3 path_optimization.py` (wykres, jeśli jest matplotlib) |
| 3.2. Najkrótsza ścieżka kubka do kuli z kubkiem pionowo przez cały ruch | `python3 robot_motion_optimization.py` → odtworzenie ruchu w pybullet |
