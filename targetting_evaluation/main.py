from targetting_evaluation.utils import eval_scenario_targeting_res


eval_path = "/media/mila/WinToUSB/Users/ropuh/mila/Data/offsets/20250802"
gt_pt = "/media/mila/WinToUSB/Users/ropuh/mila/Data/offsets/targets_gt.csv"
output_dir_pth = "/media/mila/WinToUSB/Users/ropuh/mila/Code/project/targetting_evaluation"

eval_scenario_targeting_res(eval_path, gt_pt, 1, output_dir_pth)