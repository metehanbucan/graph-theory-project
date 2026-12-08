# Graph Theory Project — Social Network Link Prediction

Python implementation of link prediction on the **SNAP Facebook Combined** social network dataset using the **Adamic-Adar** similarity index.

## Overview

- Loads an undirected social graph from `data/facebook_combined.txt`
- Splits existing edges into **80% training** and **20% positive test** sets
- Generates balanced **negative test edges** (non-existent node pairs)
- Computes **Adamic-Adar scores** for candidate pairs:
  $$\text{AA}(u, v) = \sum_{w \in N(u) \cap N(v)} \frac{1}{\log |N(w)|}$$
- Evaluates classification accuracy against the mean score threshold

## Getting Started

```bash
# Clone the repository
git clone https://github.com/metehanbucan/graph-theory-project.git
cd graph-theory-project

# Run link prediction evaluation (no external libraries required)
python main.py
```

## Project Structure

```text
graph-theory-project/
├── main.py                   # Graph loading, train/test split, Adamic-Adar scoring & evaluation
└── data/
    └── facebook_combined.txt # SNAP Facebook social circles edge list
```
