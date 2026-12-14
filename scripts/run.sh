# export CUDA_VISIBLE_DEVICES=1
# export DETECTRON2_DATASETS='[root path of datasets]'
export RSIB_CKPT='pretrained/RSIB.pth'

RESULTS='outputs/pcs_isaid'

# sh scripts/train.sh configs/vitb_384_isaid.yaml 2 $RESULTS
sh scripts/eval.sh configs/vitb_384_isaid.yaml 2 $RESULTS


RESULTS='outputs/pcs_dlrsd'

# sh scripts/train.sh configs/vitb_384_dlrsd.yaml 2 $RESULTS
sh scripts/eval.sh configs/vitb_384_dlrsd.yaml 2 $RESULTS

