<div align="center">
<img src="./documents/logo-epfl.png" alt="Example Image" width="192" height="108">
</div>

<div align="center">
Ecole Polytechnique Fédérale de Lausanne
</div> 
<div align="center">
COM-490 - Large-scale data science for real-world data
</div> 


# Robust Journey Planning

## Table of Contents

- [Repository Structure](#repository-structure)
- [How-To](#how-to)
- [Contributors](#contributors)

## Repository Structure
The repository is structured as follow:
```
.
├── code
│   ├── delay_predictor.py
│   ├── final.ipynb
│   ├── imports.py
│   ├── planner.py
│   ├── routing.py
│   └── tables.py
├── documents
│   ├── instructions.md
│   └── logo-epfl.png
└── README.md
```

- The [code](./code/) folder contains all the python files that run the routing algorithm.

### Description of the code files
- [delay_predictor.py](./code/delay_predictor.py): define the prediction model
- [imports.py](./code/imports.py): handles the set up of the project (spark session, etc.)
- [planner.py](./code/planner.py): defines the visualization of the routing algorithm
- [routing.py](./code/routing.py): contains the routing algorithm
- [tables.py](./code/tables.py): contains functions that create the necessary tables
- [final.ipynb](./code/final.ipynb): main script that runs the pipeline.

## How-To 
In order to use the application, you have to follow these steps:
1. Open the [final.ipynb](./code/final.ipynb) notebook
2. If you want the change or add a region, in section **Choose your region**, modify this line:

```
LOCATIONS = ['Lausanne', 'Ouest lausannois']
```

You can choose any regions from the DataFrame *df_regions_select* (in the cell above).

3. Then run the required section (those not marked as optional)
4. You are now ready to use the planner !

**N.B.**: if you use other regions than Lausanne, please make sure that the constant LOAD_MODEL is set to **False** !

## Contributors
This repository has been elaborated by Vincent Roduit, Sophie Strebel, Mina Tang, Florian Comte and Mathieu Lemoine during the 2025 spring semester at EPFL as a mandatory part of the course *COM-490 - Large-scale data science for real-world data*.