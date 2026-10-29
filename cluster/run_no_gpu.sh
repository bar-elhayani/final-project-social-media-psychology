#!/bin/bash

#SBATCH --partition main        ### Specify partition name where to run a job.
#SBATCH --time 5-00:00:00       ### Job running time limit. Make sure it is not exceeding the partition time limit! Format: D-H:MM:SS
#SBATCH --job-name 'Jupyter_notebook'     ### Name of the job. replace my_job with your desired job name
#SBATCH --output /home/avamit/jupyter_log_cpu/job-%J.out     ### Output log for running job - %J is the job number variable
#SBATCH --mail-user=avamit@post.bgu.ac.il    ### User's email for sending job status
#SBATCH --mail-type=ALL        ### Conditions when to send the email. ALL,BEGIN,END,FAIL, REQUEU, NONE

#SBATCH --gpus=0            ### number of GPUs, ask for more than 1 only if you can parallelize your code for multi GPU
##SBATCH --gpus=rtx_3090:1
##SBATCH --mem=40G              ### ammount of RAM memory
##SBATCH --cpus-per-task=12     ### number of CPU cores

### Print some data to output file ###
echo `date`
echo -e "\nSLURM_JOBID:\t\t" $SLURM_JOBID
echo -e "SLURM_JOB_NODELIST:\t" $SLURM_JOB_NODELIST "\n\n"

### Start you code below ####
module load anaconda            ### load anaconda module (must present when working with conda environments)
source activate gpu_env          ### activating environment, environment must be configured before running the job
jupyter-notebook 
#python run_mlm.py --model_name_or_path bert-base-uncased --train_file /home/aviade/HCW_Corona_Bias_Per_Month/01012020_01042020/53k_individual_hcp_author_tweets_01012019_06122020_cleaned_2020-01-01_2020-04-01_ready_for_bert.txt --do_train --line_by_line --seed 7 --output_dir /home/aviade/HCW_Corona_Bias_Per_Month/01012020_01042020/seed_7/ --overwrite_output_dir

#python run_mlm.py --model_name_or_path bert-base-uncased --train_file /home/aviade/Coronavirus_Healthcare_Workers/Bias/53K_HCW_by_Classifier/2019/53k_individual_hcp_author_tweets_01012019_06122020_2019_filtered_cleaned_no_empty_lines_no_empty_lines.txt --do_train --line_by_line --seed 42 --output_dir /home/aviade/Coronavirus_Healthcare_Workers/Bias/53K_HCW_by_Classifier/2019/seed_42/ --overwrite_output_dir
