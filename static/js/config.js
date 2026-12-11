/*
 * Single place to set the project links.
 * Every element with data-link="<key>" gets its href from here.
 * Leave a value empty ("") and the button is shown as "Soon" (not clickable).
 */
window.RAWSLAM_LINKS = {
  paper: "https://arxiv.org/abs/2609.20589",
  code: "",           // e.g. "https://github.com/robotics-upo/RawSLAM"
  dataset: "",        // e.g. "https://huggingface.co/datasets/<org>/RawSLAM"
  lab: "https://robotics.upo.es/"
};

/* Per-scene download link of the dataset scene cards ({dataset} = the link above, {scene} = folder name).
   For per-scene zip files use e.g. "{dataset}/resolve/main/{scene}.zip". */
window.RAWSLAM_SCENE_URL = "{dataset}/tree/main/{scene}";

/* Hugging Face dataset id used in the download commands on getting-started.html */
window.RAWSLAM_HF_REPO = "<org>/RawSLAM";
/* GitHub repository used in the clone commands on getting-started.html */
window.RAWSLAM_GIT_REPO = "https://github.com/<org>/RawSLAM.git";
