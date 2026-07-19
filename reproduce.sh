#### For RIVS_M3FD
python reproduce.py --config_file params_deg.yml \
--ir_input /data/irsr_dataset/irsr_m3fd/ir \
--vis_input /data/irsr_dataset/irsr_m3fd/vis \
--gtir_output /data/irsr_dataset/RIVS_m3fd/ir \
--lqir_output /data/irsr_dataset/RIVS_m3fd/ir_lq \
--gtvis_output /data/irsr_dataset/RIVS_m3fd/vis \
--scale 2 \
--height 480 \
--width 640 \

# #### For RIVS_LLVIP
# python reproduce.py --config_file params_deg.yml \
# --ir_input /data/irsr_dataset/irsr_llvip/ir \
# --vis_input /data/irsr_dataset/irsr_llvip/vis \
# --gtir_output /data/irsr_dataset/RIVS_llvip/ir \
# --lqir_output /data/irsr_dataset/RIVS_llvip/ir_lq \
# --gtvis_output /data/irsr_dataset/RIVS_llvip/vis \
# --scale 4 \
# --height 512 \
# --width 640 \