/*
 * Single place to set the project links.
 * Every element with data-link="<key>" gets its href from here.
 * Leave a value empty ("") and the button is shown as "Soon" (not clickable).
 */
window.RAWSLAM_LINKS = {
  paper: "https://arxiv.org/abs/2609.20589",
  code: "",           // e.g. "https://github.com/robotics-upo/RawSLAM"
  dataset: "https://huggingface.co/datasets/marinaog00/RawSLAM",   // part 1 (part 2: see RAWSLAM_SCENE_LINKS.candles)
  lab: "https://robotics.upo.es/",
  guide: ""          // getting-started page: set to "getting-started.html" when it is ready
};

/* Download page of each scene of the dataset cards (the dataset is split in two repositories:
   part 1 = marinaog00/RawSLAM, part 2 = marinaog002/rawslam2 with candles). */
window.RAWSLAM_SCENE_LINKS = {
  bottles:     "https://huggingface.co/datasets/marinaog00/RawSLAM/blob/main/bottles_light.zip",
  boxes:       "https://huggingface.co/datasets/marinaog00/RawSLAM/blob/main/boxes_light.zip",
  cabin:       "https://huggingface.co/datasets/marinaog00/RawSLAM/blob/main/cabin_light.zip",
  candles:     "https://huggingface.co/datasets/marinaog002/rawslam2/blob/main/candles.zip",
  christmas:   "https://huggingface.co/datasets/marinaog00/RawSLAM/blob/main/christmas_light.zip",
  coat_rack:   "https://huggingface.co/datasets/marinaog00/RawSLAM/blob/main/coat_rack2.zip",
  coffee:      "https://huggingface.co/datasets/marinaog00/RawSLAM/blob/main/coffee_light.zip",
  kitchen:     "https://huggingface.co/datasets/marinaog00/RawSLAM/blob/main/kitchen2_light.zip",
  nerdy_robot: "https://huggingface.co/datasets/marinaog00/RawSLAM/blob/main/nerdy_robot_light.zip",
  small_city:  "https://huggingface.co/datasets/marinaog00/RawSLAM/blob/main/small_city.zip"
};

/* GitHub repository used in the clone commands on getting-started.html */
window.RAWSLAM_GIT_REPO = "https://github.com/<org>/RawSLAM.git";
