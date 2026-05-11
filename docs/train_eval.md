# DiffusionDrive Training and Evaluation

## 1. Cache dataset for faster training and evaluation
```bash
# cache dataset for training
python navsim/planning/script/run_dataset_caching.py agent=diffusiondrive_agent experiment_name=training_diffusiondrive_agent train_test_split=navtrain

# cache dataset for evaluation
python navsim/planning/script/run_metric_caching.py train_test_split=navtest cache.cache_path=$NAVSIM_EXP_ROOT/metric_cache
```

## 2. Training
If your training machine does not have network access, you should download the pretrained ResNet-34 model from [huggingface](https://huggingface.co/timm/resnet34.a1_in1k) and upload it to your training machine. You should also download the [clustered anchors](https://github.com/hustvl/DiffusionDrive/releases/download/DiffusionDrive_88p1_PDMS_Eval_file/kmeans_navsim_traj_20.npy)

Before starting training, ensure that you correctly set the `bkb_path` to the path of the downloaded pretrained ResNet-34 model. Additionally, set the `plan_anchor_path` to the path of the downloaded clustered anchors in the file located at `/path/to/DiffusionDrive/navsim/agents/diffusiondrive/transfuser_config.py`.

```bash
python /home/nannan/FlowRL/navsim/planning/script/run_training.py \
        agent=flow_rl_agent \
        experiment_name=training_flowrl_agent  \
        train_test_split=navtrain  \
        split=trainval   \
        trainer.params.max_epochs=105 \
        cache_path="${NAVSIM_EXP_ROOT}/training_cache/" \
        use_cache_without_dataset=True  \
        force_cache_computation=False 
```

## 3. Evaluation
You can use the following command to evaluate the trained model `export CKPT=/path/to/your/checkpoint.pth`, for example, you can download the our provided checkpoint from [huggingface](https://huggingface.co/hustvl/DiffusionDrive), and set `CKPT=/path/to/downloaded/huggingface_diffusiondrive_agent_ckpt/diffusiondrive_navsim_88p1_PDMS.pth`:
```bash
python /home/nannan/FlowRL/navsim/planning/script/run_pdm_score.py \
        train_test_split=navtest \
        agent=flow_rl_agent \
        worker=ray_distributed \
        agent.checkpoint_path=/home/nannan/FlowRL/ckpts/flowrl_epoch_9_step_13300_ckpt \
        experiment_name=flowrl2_agent_eval
```

## 4. Training_Flow_RL
```bash
python /home/nannan/FlowRL/navsim/planning/script/run_training.py \
        agent=flow_rl_agent \
        experiment_name=training_flowrl2_agent \
        train_test_split=navtrain \
        agent.checkpoint_path=ckpts/epoch_104_step_139650_ckpt_loss_fix \
        split=trainval \
        trainer.params.max_epochs=10 \
        trainer.params.strategy=ddp_find_unused_parameters_true \
        cache_path="${NAVSIM_EXP_ROOT}/training_cache_v2/" \
        use_cache_without_dataset=True \
        force_cache_computation=False
```

