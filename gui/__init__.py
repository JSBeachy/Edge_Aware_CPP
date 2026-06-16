"""Segmentation GUI (PySide6 + PyVista, MVC).

A desktop front-end for the robot-aware mesh segmentation in
``Reachability_Parallel.py``: load a mesh, reposition it with sliders, run the
reachability segmentation off the UI thread, and inspect the cell-coloured
result and per-point robot configurations.

Run with::

    python -m gui
"""
