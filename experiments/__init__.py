"""
Experiments Package
===================

Contains the main experimental protocols:

- baseline: Control experiments and calibration
- summoning: The main "Entropic Bridge" experiment
"""

from .summoning import EntropicBridgeExperiment

__all__ = ['EntropicBridgeExperiment']
