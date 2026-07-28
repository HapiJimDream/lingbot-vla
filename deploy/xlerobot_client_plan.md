现在要写一个基于lingbotvla xlerobot机器人client端控制脚本(接收服务端推理通信, 并控制机器人), 实现一个简单易懂的版本, 以下是参考代码: 

1) 服务端部署部分代码: 
export TOKENIZERS_PARALLELISM=false
export QWEN25_PATH=/data/coding/models/Qwen2.5-VL-3B-Instruct
python -m deploy.lingbot_vla_policy \
 --model_path /root/autodl-tmp/outputs/lingbot/xlerobot_v1/checkpoints/global_step_700/hf_ckpt \
 --use_compile \
 --use_length 25 \
 --num_denoising_step 5 

 2) 开环评估代码参考: 
export QWEN25_PATH=/root/autodl-tmp/model/Qwen2.5-VL-3B-Instruct

python scripts/open_loop_eval.py \
--model_path /root/autodl-tmp/outputs/lingbot/xlerobot_v1/checkpoints/global_step_700/hf_ckpt \
    --data_path /root/autodl-tmp/aidata/cube_stacking_merged_validate \
    --norm_path /home/jim/AiSpace/lingbot-vla/assets/norm_stats/xlerobot_v1.json \
    --traj_ids 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 \
    --use_length 50 \
    --num_denoising_step 10 \
    --save_plot_path ./open_loop_results/700_cube_stacking_merged_validate 2>&1 | tee  ./open_loop_results/700_cube_stacking_merged_validate.log

3) 客户端接口程序入口参考: @examples/lingbotvla/websocket_client_policy.py

4) 机器人控制部分参考(目录: /home/jim/AiSpace/lerobot, 只看控制部分, 不用管模型, 这个是smolvla的模型, 和lingbotvla无关): python -m lerobot.async_inference.robot_client \
        --server_address=127.0.0.1:8080 \
        --robot.type=bi_so_follower \
        --robot.left_arm_config.port=/dev/ttyLeftArm \
        --robot.right_arm_config.port=/dev/ttyRightArm \
        --robot.id=bimanual_follower \
        --robot.left_arm_config.cameras="{
          head: {type: opencv, index_or_path: '/dev/camHead', width: 640, height: 480, fps: 30},
          left: {type: opencv, index_or_path: '/dev/camLeft', width: 640, height: 480, fps: 30}
        }" \
        --robot.right_arm_config.cameras="{
          right: {type: opencv, index_or_path: '/dev/camRight', width: 640, height: 480, fps: 30}
        }" \
        --task="Place the object in the tray" \
        --policy_type=smolvla \
        --pretrained_name_or_path=/root/autodl-tmp/smolvla_multi_task/checkpoints/025000/pretrained_model_infer/ \
        --actions_per_chunk=50 \
        --chunk_size_threshold=0.5 \
        --aggregate_fn_name=weighted_average \
        --policy_device=cuda \
        --debug_visualize_queue_size=True lerobot的推理中的机器人控制操作, 并把提取必要入参