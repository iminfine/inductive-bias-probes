# Inductive Bias Probes

Source code for the paper ["What Has a Foundation Model Found? Using Inductive Bias to Probe for World Models"](https://arxiv.org/abs/2507.06952) by Keyon Vafa, Peter G Chang, Ashesh Rambachan, and Sendhil Mullainathan. 

Project page for the LSSAR experiments: https://baopu-lab.github.io/

If you use the original inductive-bias probe framework, please cite:

```bibtex
@inproceedings{vafa2025world,
  title={What Has a Foundation Model Found? Using Inductive Bias to Probe for World Models},
  author={Vafa, Keyon and Chang, Peter G and Rambachan, Ashesh and Mullainathan, Sendhil},
  booktitle={International Conference on Machine Learning},
  year={2025},
}
```

If you use the LSSAR model or checkpoints added in this repository, please also
cite:

```bibtex
@inproceedings{gao2026softplus,
  title={Softplus Attention with Re-weighting Boosts Length Extrapolation in Large Language Models},
  author={Bo Gao and Michael W. Spratling and Letizia Gionfrida},
  booktitle={Proceedings of the International Conference on Machine Learning (ICML)},
  year={2026}
}
```
![alt text](inductivebiasprobes/experiments/physics/figs/forces_earth.gif)

# Setup

After downloading the repo, go inside the `inductive-bias-probes` folder. 

First, make sure you have `pipx` installed.
```
sudo apt install pipx
pipx install uv
pipx ensurepath
source ~/.bashrc
```

Then, create a virtual environment and install the dependencies with `uv`.

```
uv venv ~/.venv --python 3.10.0
source ~/.venv/bin/activate
uv pip install -e '.[dev]'
uv pip install -e '.[ssm]' --no-build-isolation
```
Run `source ~/.venv/bin/activate` to activate the virtual environment.  

You may also want to log into `wandb` via `wandb login`.

## Data generation

The dataset used for pretraining in the physics experiments is large. Make sure the data directory is set up so that it can store a lot of data -- go to the `inductivebiasprobes/paths.py` file and make sure the `DATA_DIR` variable is set accordingly. 

To generate data for pretraining, go to `inductivebiasprobes/experiments/physics`. Run the following command:

```
python generate_data.py
```
For quick prototyping, pass in `--num_train_trajectories 1000`. 

## Pretraining

The training code is based on Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) library. To train the model, run the following in `inductivebiasprobes/experiments/physics`. Note the following code assumes 8 GPUs. You can also download the checkpoints used in the paper [from here](https://drive.google.com/drive/folders/1qfdwQE2LpeZ1shGyrbX5y4xwze-DLbCF?usp=share_link).

```
NUM_GPUS=8
torchrun --nproc_per_node=$NUM_GPUS train_model.py --config ntp_config --gradient_accumulation_steps $NUM_GPUS  --max_iters 600_000 --plot_trajectory  --batch_size 64 --eval_interval 250 --eval_iters 1    
```

To train the LSSAR variant used in our follow-up physics experiments, use the
same next-token prediction setup with `--model_type lssar`. In this codebase,
the LSSAR sharpening parameter is initialised with a layer-dependent schedule
and is learnable by default, so the default LSSAR configuration is sufficient.

```
NUM_GPUS=8
torchrun --nproc_per_node=$NUM_GPUS train_model.py --config ntp_config --model_type lssar --gradient_accumulation_steps $NUM_GPUS --max_iters 600_000 --plot_trajectory --batch_size 64 --eval_interval 250 --eval_iters 1
```

Released LSSAR checkpoints for the physics experiments are available from
Figshare:

```
https://figshare.com/s/38b0337f7af38ba73dd2
```

After downloading, place the next-token checkpoint at:

```
inductivebiasprobes/checkpoints/physics/lssar/next_token/ckpt.pt
```

If the downloaded archive already contains the `lssar/...` checkpoint directory
structure, copy or extract it directly under
`inductivebiasprobes/checkpoints/physics/`.

To plot an animation of the model's predictions, run the following:

```
python plot_solar_system_orbits.py
```
That will create a gif in the `figs` directory, which will look like this:
![alt text](inductivebiasprobes/experiments/physics/figs/solar_system_orbit_predictions.gif)

## Adapting to new tasks
Run the following command to fine-tune the model on the small sample of force vectors in our solar system created in the `generate_data.py` script. The command below uses 1 GPU (make sure you're in the `inductivebiasprobes/experiments/physics` directory).

```
python train_model.py --config force_vector_config --pretrained next_token --learning_rate 2e-4 --max_iters 10_000 --batch_size 64 --eval_interval 10 
```

For LSSAR, use the same transfer-learning setup with `--model_type lssar`:

```
python train_model.py --config force_vector_config --pretrained next_token --model_type lssar --learning_rate 2e-4 --max_iters 10_000 --batch_size 64 --eval_interval 10
```

When that's done, run the following command to plot the model's force predictions:
```
python plot_forces.py
```
To explicitly plot the LSSAR force-vector checkpoint together with the Softmax
baseline, run:

```
python plot_forces.py --lssar_checkpoint next_token_pt_force_vector_transfer --softmax_checkpoint next_token_pt_force_vector_transfer
```

This will create both static images and a gif of the model's force predictions like the following. 

![alt text](inductivebiasprobes/experiments/physics/figs/forces_earth.gif)

To see what the oracle predictions look like, run the following command:
```
python fit_force_vector_oracle.py
```
This will save a folder called `scratch/oracle`.  To plot those, replace the predictions in `plot_forces.py` with the oracle predictions. 

For the symbolic regressions, we fine-tune on data from multiple solar systems. Run the following command:

```
python train_model.py --config force_magnitude_config --pretrained next_token --max_iters 10_000 --batch_size 64 --eval_interval 50 
```

For the corresponding LSSAR force-magnitude model, run:

```
python train_model.py --config force_magnitude_config --pretrained next_token --model_type lssar --max_iters 10_000 --batch_size 64 --eval_interval 50
```

To get the symbolic regression equations, run 
```
python fit_symbolic_regression.py
```
Note that the equations might be slightly different from the ones in the paper due to random seeds. 

To run symbolic regression on the LSSAR force-magnitude checkpoint, use:

```
python fit_symbolic_regression.py --model_type lssar
```

The LSSAR force-vector and force-magnitude checkpoints are expected at:

```
inductivebiasprobes/checkpoints/physics/lssar/next_token_pt_force_vector_transfer/ckpt.pt
inductivebiasprobes/checkpoints/physics/lssar/next_token_pt_force_magnitude_transfer/ckpt.pt
```

If you use the released LSSAR checkpoints instead of re-running fine-tuning, you
can skip the LSSAR fine-tuning commands above and directly run the plotting or
symbolic-regression commands.

To get the LLM force predictions, make sure you have the following environment variables set:

```
export OPENAI_API_KEY=...
export ANTHROPIC_API_KEY=...
export GOOGLE_API_KEY=...
```

Then, run the following command. Make sure to set the `model` variable in `get_llm_forces.py` to the model you want to use (e.g. `"o3"`, `"claude-sonnet-4-20250514"`, `"gemini-2.5-pro"`).
```
python get_llm_forces.py
```
To plot the LLM force predictions, run the following command.
```
python plot_llm_forces.py
```

The code for the inductive bias probes for physics and the lattice and Othello experiments will be added soon. We're also working on sharing model checkpoints and the larger datasets. 

# Inductive Bias Probe

Once you have a pretrained model, we can apply the inductive bias probe by following the steps listed below.

## Random output data generation
To generate the random binary output dataset used for the inductive bias probes, run the following command:
```
python generate_white_noise_and_oracle_predictions.py --val_different_sequence
```
To generate the dataset used in the modified setup described in Appendix B.1, run the following command:
```
python generate_white_noise_and_oracle_predictions.py
```
Note that in addition to generating the random output dataset, each of these commands will also fit a linear model and an MLP and save their extrapolations.

## Adapting to New Tasks
Run the following command to fine-tune the pretrained next-token predictor on the generated dataset:
```
python train_model.py --config white_noise_config --pretrained next_token --white_noise_dataset_size 100 --max_iters 100
```
Once the finetuning tasks are finished, run the following commands to compute the inductive bias metrics on the extrapolations generated by your model:
```
python compute_inductive_bias.py
```
This will generate the figure shown below.
![alt text](inductivebiasprobes/experiments/physics/figs/oracle_calibration.png)


# Other Experiments
The code to reproduce results for the Lattice and Othello experiments can be found in `inductivebiasprobs/experiments/gridworld/` and `inductivebiasprobs/experiments/othello/`, respectively. Refer to the `README.md` file in each directory for details.

# Acknowledgments

This repository builds on the original
[inductive-bias-probes](https://github.com/iminfine/inductive-bias-probes)
codebase by Keyon Vafa, Peter G Chang, Ashesh Rambachan, and Sendhil
Mullainathan. We are grateful to the original authors for releasing their code
and experimental framework.
