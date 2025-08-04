rid_list=(24199)
# rid_list=("19890")
suffix="v0"
# dbcf16-3*10 as v0
for rid in ${rid_list[@]}; do
    video_path="./background-extract/${rid}/full_image_cut30_720p.mp4"
    mask_path="./background-extract/${rid}/full_alpha_cut30_720p_expand.mp4"
    output_path="./background-extract/${rid}/"
    python run_diffueraser.py --input_video $video_path --input_mask $mask_path --max_img_size 1280 --save_path $output_path --video_length 30
    # mv $output_path/diffueraser_result.mp4 $output_path/de-30-${rid}-${suffix}.mp4
    # aws s3 cp $output_path/de-30-${rid}-${suffix}.mp4 s3://background-extract/${rid}/de-30-${suffix}.mp4
done
