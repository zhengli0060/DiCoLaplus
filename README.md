# Divide-and-Conquer Causal Structure Learning 


This repository contains the reference implementation of the **DiCoLaplus** framework, as proposed in the paper *"Divide-and-Conquer Causal Structure Learning in the Possible Presence of Latent Variables"*.

The original conference implementation is preserved in [`DiCoLa/Recursive_PAG.py`](DiCoLa/Recursive_PAG.py), with the main entry point being the [`DiCola_learner`](DiCoLa/Recursive_PAG.py) function.

**DiCoLaplus** is implemented in [`DiCoLaplus/Recursive_PAG.py`](DiCoLaplus/Recursive_PAG.py), with the main entry point being `DiCoLaplus_learner`. 


## 😀 Key Function

### `DiCola_learner` / `DiCoLaplus_learner`
**Parameters:**
- `observed_data` (`pd.DataFrame`): The input dataset provided as a pandas DataFrame with column names representing variables.
- `leaf_node_learner` (`callable`): A callable function (algorithm) used to learn the causal structures of leaf sub-problems.
- `alpha` (`float`): The significance level used for conditional independence (CI) tests.
- `ci_type` (`str`): The type of CI test to perform. Options include:
  - `'Fisher_Z'`: Fisher's Z test.
  - `'D_sep'`: Oracle CI test.

**Returns:**
- `dict`: A dictionary containing the learning results and some metrics:
  - `'PAG.DataFrame'`: The learned Partial Ancestral Graph (PAG) represented as a DataFrame.
  - `'CI_num'`: The total number of conditional independence tests performed.
  - `'runtime_sec'`: The total runtime of the method in seconds.

## Usage
Please refer to [`examples.py`](examples.py) for a complete demonstration of how to run the algorithm on sample data.


## Prerequisites & Requirements
The code is implemented in **Python 3.11.15** with the following dependencies:

- `numpy==2.4.6`
- `scipy==1.17.1`
- `pandas==3.0.6`
- `networkx==3.6.1`




## 📝 Citation
If you use this code, please cite the following paper:

    @article{li2026divide,
      title={Divide-and-Conquer Causal Structure Learning in the Possible Presence of Latent Variables},
      author={Li, Zheng and Xie, Feng and Wang, Ruxin and Cai, Ruichu and Zhang, Kun and Zhang, Hao},
      year={2026}
      }

Please feel free to reach out if you have any questions or suggestions for improvement to zhengli0060@gmail.com
