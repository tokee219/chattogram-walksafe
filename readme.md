# Chattogram WalkSafe
AI-Based Footpath Accessibility & Obstruction Detection System

Course: CSE 466 - Python-Based Project
Instructor: Sourav Adhikary

## Project Overview
Many footpaths in Chattogram are blocked by parked vehicles, shop goods,
garbage, construction materials, and temporary stalls. This forces people
to walk on busy roads. Chattogram WalkSafe uses Computer Vision to detect
these obstructions, classify how blocked a footpath is, and record where
the problem happens. The goal is to help authorities decide which
locations need attention first.

## Features
- Detect footpath obstructions in uploaded images (YOLO)
- Classify each footpath as Clear, Partially Blocked, or Heavily Blocked
- Save location data for each report
- Dashboard with a map that highlights high-priority locations

## Technologies
- Python
- Ultralytics YOLO
- OpenCV
- Streamlit (dashboard)
- Folium (map)
- Pandas

## System Workflow
![Flowchart](docs/flowchart.png)

## Project Status
Proposal stage. Dataset collection and model training are planned next.

## Team
| Name | ID |
|------|----|
| Arfanul Hoque Chowdhury | 233015512 |
| Saifa Anan | 233017012 |

## Proposal
See [docs/Project Proposal.pdf](docs/Project Proposal.pdf)

