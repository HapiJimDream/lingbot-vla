# xlerobot config

# compute_norm
```
CUDA_VISIBLE_DEVICES=0 bash train.sh scripts/compute_norm.py ./configs/vla/xlerobot_v1.yaml
```

# train
```
# without depth
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train.sh tasks/vla/train_lingbotvla.py ./configs/vla/xlerobot_v1.yaml 2>&1 | tee /root/autodl-tmp/outputs/lingbot/train_xlerobot.log
```

# eval
unset
```
export QWEN25_PATH=/root/autodl-tmp/model/Qwen2.5-VL-3B-Instruct

python scripts/open_loop_eval.py \
--model_path /root/autodl-tmp/outputs/lingbot/xlerobot_v1/checkpoints/global_step_1400/hf_ckpt \
    --data_path /root/autodl-tmp/aidata/cube_stacking_merged_validate \
    --norm_path /home/jim/AiSpace/lingbot-vla/assets/norm_stats/xlerobot_v1.json \
    --traj_ids 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 \
    --use_length 50 \
    --num_denoising_step 10 \
    --save_plot_path ./open_loop_results/1400_cube_stacking_merged_validate 2>&1 | tee  ./open_loop_results/1400_cube_stacking_merged_validate.log
```

#服务端部署
```
export TOKENIZERS_PARALLELISM=false
export QWEN25_PATH=/root/autodl-tmp/model/Qwen2.5-VL-3B-Instruct
python -m deploy.lingbot_vla_policy \
 --model_path /root/autodl-tmp/outputs/lingbot/xlerobot_v1/checkpoints/global_step_1750/hf_ckpt \
 --use_compile \
 --use_length 25 \
 --num_denoising_step 5 
``` 
\
 #--port 8006 #默认端口


 #客户端部署
 python -m deploy.xlerobot_robot_client \
    --host 127.0.0.1 --port 8006 \
    --left_arm_port /dev/ttyLeftArm --right_arm_port /dev/ttyRightArm \
    --cam_head /dev/camHead --cam_left /dev/camLeft --cam_right /dev/camRight \
    --task "Place large cube on coaster. Then place small cube on large cube" \
    --max_steps 50 \
    --dry_run 

    
python -m deploy.xlerobot_robot_client \
    --host 127.0.0.1 --port 8006 \
    --left_arm_port /dev/ttyLeftArm --right_arm_port /dev/ttyRightArm \
    --cam_head /dev/camHead --cam_left /dev/camLeft --cam_right /dev/camRight \
    --task "Place large cube on coaster. Then place small cube on large cube"