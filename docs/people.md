# People on the plan

`floor people <folder> --scale <metres per plan pixel>` finds the people in recorded videos of several cameras, and shows them
as dots on the floor plan. `floor people demo` shows a scene that comes with the tool, with its people already found.

    uv run --extra detector -p 3.12 floor people shop --scale 0.02

On one minute of real video from two cameras in an open gym, the detector found 72 in 100 people in full view. A person found in
both cameras became one dot 84% of the time. With a crowd in the gym it was 88 in 100, and 80%. In computer-made warehouses, 91 in
100 people in full view had their dot in a busy room, 94 in a quiet one and 60 in a crowd. A dot is typically 0.14 to 0.16 m from the
true place there. People with hidden legs are often missed or placed wrongly, and 28 in 100 dots of the quiet room showed nobody.
[All results](#how-well-it-works).

**Do not count visitors with it, or say how long one person stayed.** Trails break and can pass to somebody else.

## What it needs

- The folder you matched with `floor open <folder>`, with the floor plan called `plan`.
- `--scale`: measure one known length on the plan. A 10 m wall that is 500 pixels long gives 0.02.
- One recorded video per camera next to its picture, with the same name: `door.jpg` and `door.mp4`.
- `starts.csv`, if the videos did not start together: the time in each video of one moment that all of them show, such as a
  door that opens. A quarter of a second matters.

      camera,seconds
      door,3.2
      till,0.0

`--rate` is the number of moments per second, 6 if you leave it out. Half the rate takes half the
time, and did [about as well](#four-longer-minutes-and-fewer-pictures-a-second) in one room. Give no more than the
pictures per second of your slowest video: otherwise the dots blink.

## Finding the people

The `detector` extra works with Python 3.10 to 3.13. It adds [onnxruntime](https://onnxruntime.ai) (MIT licence) and uses D-FINE
small, a ready-made detector. The model is
[ustc-community/dfine_s_coco](https://huggingface.co/ustc-community/dfine_s_coco), licensed Apache-2.0, in the
[converted form](https://huggingface.co/onnx-community/dfine_s_coco-ONNX) by onnx-community.

- The first run downloads it, 42 MB, to `~/.cache/camera-floor-map`. A file that is not the tested one is refused. This is the
  only time the tool uses the internet. The videos stay on your computer.
- To use it without internet, download `onnx/model.onnx` from the converted form elsewhere and give it with
  `--weights <file>`. That file is not checked.
- The command first times itself on one picture, and says how long the videos will take.
- The boxes are saved as `boxes.csv` in the folder and used again the next time. Delete the file to look again, for example at
  a higher rate. A picture with nobody has a line without a box.

## Boxes of your own detector

Without the extra, put `boxes.csv` in the folder yourself: one line per box, in pixels of the camera's video.

    camera,seconds,left,top,right,bottom,score
    door,0.0,412,180,468,340,0.91

The videos are then read only for their size and for people's colours. Without a video, the boxes are in pixels of the
picture. If your detector looked at fewer than 6 pictures a second, give that number as `--rate`.

Add a line with empty box fields, such as `door,0.5,,,,,`, for each picture where your detector found nobody: without these lines, a
quiet view looks like a slow camera, and a false box that shows for a moment can become a dot.

A camera matched on a picture corrected by the lens tool needs this file too, with the boxes in pixels of that picture and no video
beside it.

## What it writes

- `people.html`: the plan with the dots, and your cameras with the boxes. It plays the videos next to it, so keep it in the
  folder. It shows the still picture for a video that is missing or that the browser cannot play. It works offline. Share it
  only with people who may see the pictures.
- `people.csv`: a line per dot per moment, with its place in plan pixels and metres, the number of its trail and the cameras
  that see it.

## How it works

In each camera, the boxes of one person form a track. A track expects its next box where its speed takes it. It goes on with
a box that overlaps that place and has much the same colours on the upper and the lower body. The colours are read from the
video each time, which adds about 3 seconds per camera for each minute of video, and are never saved. Without a video, speed
and overlap decide alone.

A track counts as a person once it has 4 boxes within one second, at 6 pictures a second. At 3 pictures a second 2 boxes are
enough, and at 2.5 or fewer one is. The tool reads from `boxes.csv` how far apart the pictures are at that time. This leaves out
most things that the detector takes for a person for a moment. It also leaves out real people who are followed only for a moment,
which is most of what it drops in a crowd. Everybody else keeps all their boxes, the first ones too. When only one
or two pictures of a camera are in the file, all their boxes count.

The feet are moved to the plan. People lean in the picture, so their feet are not always in the middle of the box's bottom edge:
the camera's fit tells which way they lean. A box ends at the nearest toe, so the place then moves 0.12 m away from the camera, to
the middle of the person. Two tracks of different cameras become one dot when they are less than 0.75 m apart
for most of the second before and the second after. They stay one dot until they are 1.5 m apart. A dot carries on the trail
that its tracks had, or else the trail of the closest earlier dot that a person can have walked from.

## How well it works

Four steps make a trail: a detector finds people in each picture, the tool follows them in each camera, puts them on the plan,
and joins what several cameras see. Each step is measured on its own here, so that you can see which one a fault comes from.

The scenes are computer-made warehouses with six cameras each, where the true place of everybody is known.
[Real cameras](#real-cameras) have their own results below. Each cell gives three rooms, for one minute at 6 pictures a second: **busy** (20 people and 16 walking robots) /
**quiet** (10 people among shelves) / **crowded** (88 people). The columns are three detectors:

- **Free**: the detector that comes with the tool, as it is.
- **Better (estimate)**: what a detector trained for your cameras could give. No such detector was run. It is a
  simulation: half of the free detector's faults on people, and half of its boxes on nobody, chosen at random and put right. Each
  figure is the middle one of five draws. The draws of the quiet room vary widely: 8 to 20 in 100 dots stand where nobody is.
- **Perfect**: exact boxes around everybody, also around the hidden part of the body. What is still wrong here is not the
  detector's.

### 1. The detector, one picture at a time

**In full view** means that head and feet both show. **Partly hidden** is anyone else with at least a fifth of the body in view.
People with less than a fifth in view are not counted.

| | Free | Better (estimate) | Perfect |
|---|---|---|---|
| People in full view who have a box, in 100 | 90 / 78 / 40 | 95 / 89 / 70 | 100 |
| Partly hidden people who have a box, in 100 | 50 / 60 / 14 | 75 / 83 / 59 | 100 |
| Boxes that are on a person, in 100, robots left aside | 94 / 83 / 98 | 97 / 92 / 99 | 100 |
| Overlap of the box with the whole body, full view, in 100 | 88 / 84 / 86 | 90 / 89 / 94 | 100 |
| the same, partly hidden | 73 / 64 / 63 | 85 / 84 / 95 | 100 |

The bottom of the box tells where somebody stands. This is how far from the true feet it puts people on the floor, by the
true numbers of the camera. Minus is too near the camera, plus is too far away. The usual error is the middle one, and the
spread holds the middle half of all errors.

| Metres on the floor | Free | Better (estimate) | Perfect |
|---|---|---|---|
| Full view, usual error | -0.10 / -0.04 / -0.11 | -0.09 / -0.04 / -0.05 | -0.06 / -0.05 / 0.00 |
| spread, busy room | -0.14 to -0.01 | -0.14 to -0.01 | -0.10 to 0.01 |
| spread, quiet room | -0.10 to 0.19 | -0.10 to 0.09 | -0.09 to 0.05 |
| spread, crowded room | -0.17 to -0.05 | -0.12 to 0.05 | -0.06 to 0.08 |
| Partly hidden, usual error | -0.13 / **0.70** / **2.30** | -0.14 / -0.08 / -0.19 | -0.16 / -0.11 / -0.20 |
| spread, busy room | -0.21 to 0.04 | -0.21 to -0.07 | -0.22 to -0.11 |
| spread, quiet room | -0.09 to 1.49 | -0.13 to 0.84 | -0.14 to -0.07 |
| spread, crowded room | -0.11 to 4.10 | -0.25 to -0.14 | -0.26 to -0.16 |

In full view the box usually ends within 0.01 of the body's height of the feet. When goods or other people hide the legs, the box
ends where the view ends, and the person seems to stand further away: usually by 0.17 of the body's height in the quiet room and
0.27 in the crowded one. In the busy room the usual box of a partly hidden person still ends at the feet.

The detector also takes all 16 walking robots for people. To compare your own detector, count a box as on a person when they
share 0.3 of their joint area.

### 2. Following people in one camera

The middle one of the six cameras, and the worst one in the second row of each pair. A **break** is a person who goes on under
another number, while in view all the time or after at most half a second out of view. Per minute counts only the time with a
track. A track **holds two people** when it is on each of them for a second or more. Tracks with too few boxes are not counted
here.

| | Free | Better (estimate) | Perfect |
|---|---|---|---|
| Time in view during which a person is followed, in 100 | 71 / 71 / 39 | 84 / 86 / 65 | 97 / 99 / 91 |
| worst camera | 62 / 55 / 21 | 78 / 72 / 55 | 96 / 98 / 89 |
| Breaks per person per minute | 6.4 / 2.2 / 9.9 | 4.6 / 2.1 / 7.2 | 2.9 / 0.6 / 8.7 |
| worst camera | 8.8 / 6.3 / 11.6 | 6.3 / 4.6 / 10.1 | 3.6 / 2.6 / 9.1 |
| Half of the time is followed for at least, seconds | 12 / 25 / 8 | 15 / 33 / 12 | 17 / 39 / 12 |
| Tracks that hold two people, in 100 | 6 / 2 / 8 | 4 / 2 / 10 | 6 / 4 / 14 |
| IDF1, the usual score for following | 49 / 48 / 29 | 56 / 67 / 43 | 61 / 75 / 48 |

Tracks without any fault would score 73 / 84 / 83, as a person who leaves the view and comes back gets a new track. In the crowd
even perfect boxes leave many breaks: people hide each other, their boxes overlap, and the following mixes them up. There the
tracking itself is the limit.

### 3. Putting them on the plan

| | Free | Better (estimate) | Perfect |
|---|---|---|---|
| Distance from the true place, typical | 0.14 / 0.14 / 0.16 m | 0.14 / 0.12 / 0.14 m | 0.12 / 0.11 / 0.11 m |
| 19 in 20 are within | 0.5 / 1.9 / 1.2 m | 0.5 / 1.2 / 0.6 m | 0.4 / 0.7 / 0.5 m |
| More than 1 m off, in 100 | 2 / 13 / 6 | 2 / 7 / 3 | 2 / 3 / 2 |

The matching of the cameras adds little to this. With 24 pairs, each clicked a pixel off, the exact point under a person lands
typically 0.02 to 0.04 m from its true place, and 19 in 20 within 0.2 m. The rest comes from the boxes.

You can check your own matching without knowing true places. In 486 trial matchings of these cameras, with 8 to 24 pairs clicked
1 to 15 pixels off, both checks followed the true error well:

- **The error of a pair left out**, which the page shows after every click. The true typical error was mostly half of it, and in 19
  of 20 cases about the same or less. Single spots can be four times as far off.
- **How far apart two cameras put the same person.** In the area that both see, the worse of the two was in 19 of 20 cases at most 1.6
  times as far from the true place. It says nothing about the rest of the floor.

Neither check shows a box that ends above the feet. In the quiet room one camera put people typically 0.6 m off, though its
matching was right to 0.03 m.

### 4. Joining the cameras, and the finished trails

The last column gives the joining faultless tracks at true places, so it shows the faults of the joining alone. Somebody has a
dot when it stands within 1 m and shows a box of that person; a dot that mixes two people counts for both. Dots of robots are
left out of the dots with nobody. A change of trail is a break on the plan, and per minute counts only the time with a dot. A
trail belongs to the person it shows longest; time on anybody else is a mix-up.

| | Free | Better (estimate) | Perfect | Joining alone |
|---|---|---|---|---|
| People in full view of a camera who have a dot, in 100 | 91 / 94 / 60 | 98 / 97 / 87 | 100 / 100 / 97 | 100 |
| Dots with nobody within 1 m, in 100 | 4 / 28 / 5 | 4 / 15 / 2 | 3 / 2 / 1 | 0 |
| Same person in two cameras, joined, in 100 | 97 / 63 / 88 | 95 / 91 / 93 | 95 / 97 / 96 | 100 |
| Joined dots that mix two people, in 100 | 2 / 2 / 11 | 2 / 1 / 9 | 2 / 0 / 7 | 0 |
| People shown twice, in 100 | 2 / 22 / 4 | 4 / 10 / 4 | 5 / 3 / 3 | 0 |
| Changes of trail per person per minute | 3.7 / 3.0 / 10.9 | 2.1 / 1.2 / 5.8 | 1.5 / 0.2 / 4.2 | 0 / 0 / 0.1 |
| Trail time spent on somebody else, in 100 | 3.4 / 1.9 / 12.5 | 6.2 / 1.8 / 11.2 | 7.9 / 9.5 / 16.1 | 0 / 0 / 0.8 |
| IDF1 on the plan | 62 / 54 / 37 | 71 / 75 / 55 | 79 / 86 / 62 | 99 / 96 / 97 |

In the quiet room 28 of 100 dots stand where nobody is. About half of them are boxes that fit nobody. The other half are people put
too far away.

A better detector finds more people and breaks fewer trails, but it does not cure the mix-ups. With perfect boxes a mix-up even
lives longer, as the trails do.

The joining does not recognise anybody. Somebody whom no camera shows for more than half a second gets a new trail.

### Four longer minutes, and fewer pictures a second

The next four minutes of the busy room, with the free detector. No setting was chosen on them. The two lower rates use every
second and every third of the same pictures.

| Moments per second | 6 | 3 | 2 |
|---|---|---|---|
| People in full view of a camera who have a dot, in 100 | 89 | 89 | 90 |
| Dots with nobody within 1 m, in 100 | 6 | 6 | 7 |
| Distance of the boxes from the true place, typical, and 19 in 20 within | 0.14, 0.8 m | 0.14, 0.8 m | 0.14, 0.8 m |
| Breaks per person per minute in the middle camera | 6.9 | 8.3 | 12.1 |
| Changes of trail per person per minute on the plan | 5.3 | 5.9 | 6.4 |
| Trail time spent on somebody else, in 100 | 8.6 | 7.3 | 7.8 |
| IDF1 on the plan | 31 | 25 | 28 |

3 or 2 moments a second find and place people about as well as 6 here, for a half or a third of the detector's work. On the
plan the trails change about 11% more often at 3, and 20% more often at 2. In a single camera the tracks break about 20% more
often at 3, and 76% more often at 2, where one box is enough for a track. The other two rooms were not tried at a lower
rate. IDF1 is lower than in the tables above because it asks for one number per person over four minutes instead of one.

### Real cameras

![Dots with short tails on the plan of a basketball court, and boxes around the same people in two cameras](people-gym.jpg)

[Watch the 12-second clip](https://pyultrasync.com/camera-floor-map/#videos).

Two cameras in one gym, one minute each time, with the free detector and the normal settings: once with the floor open and
people walking, once with a crowd of 25 to 30 among chairs and tables. The picture shows the open floor.

| | Open floor | Crowd |
|---|---|---|
| People in full view who have a box, in 100 | 72 | 88 |
| Partly hidden people who have a box, in 100 | 30 | 35 |
| Distance between the places two cameras give one person, typical | 0.25 m | 0.20 m |
| the same, more than 1 m, in 100 | 5 | 16 |
| Same person found in both cameras, joined, in 100 | 84 | 80 |
| Joined dots that mix two people, in 100 | 4 | 8 |
| Changes of trail per person per minute | 10.4 | 8.0 |
| Trail time spent on somebody else, in 100 | 7 | 8 |

- **Hidden feet cause most of the large distances.** In a sample of 120 moments in the crowd, 11 of the 14 over 1 m had feet
  hidden in at least one camera. Place cameras so that they see feet.
- **Small people are missed.** On the open floor one camera found 92 in 100 people in full view. The other, which sees many of
  them far away, found 59.
- **People side by side are swapped or merged.** That happens often on the open floor, where many walk in pairs.
- **Dummies look like people.** In one view of a shop, more than half of the boxes were on dummies and clothes racks.

The boxes were checked by eye, by the AI agent that ran the test. The other rows use the boxes that come with the videos, which
leave many people out, so dots with nobody are not counted. Longer videos and live cameras are untested.

Gym videos: [MEVA](https://mevadata.org) by Kitware and IARPA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Heads blurred, lens curve removed, points and lines added. Shop video: EC Funded
[CAVIAR](https://homepages.inf.ed.ac.uk/rbf/CAVIAR/) project/IST 2001 37540.

### A better detector

To use a better detector, put its boxes in `boxes.csv` as [described above](#boxes-of-your-own-detector).

Scenes: [PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) by NVIDIA,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the true boxes of partly hidden people are computed, and end 0.01 to 0.02 of
the body's height below the real outline.

## Where it can improve

If you can help with one of these, [open an issue](https://github.com/pyultrasync/camera-floor-map/issues).

- **People with hidden feet.** In the gym, 30 and 35 in 100 partly hidden people got a box. A detector that guesses the whole body
  would help.
- **People who sit or crouch, and small children.** They can be left out, so a place without a dot can have somebody in it. A box is
  left out when it is too short for a standing person at that spot, or much shorter than the same person's boxes half a second before
  and after, because the feet are then likely hidden. The command prints how many boxes it left out for each camera. One box that is
  much too tall can also hide its person for about a second. With boxes on fewer than 20 different spots only the second rule works,
  and with a curved fit neither does, so there a person with hidden feet has a dot too far away. A way to tell sitting from hidden
  would help.
- **Trails that last.** They changed 10.4 times per person per minute on the open floor of the gym and 8.0 in its crowd. People close
  to each other can swap their trails when they dress alike, or when there is no video. In a crowd the following breaks often even
  with perfect boxes, so a better way to follow would help there.
- **Videos out of step.** One person then becomes two dots. The command prints how many dots have another dot 0.75 to 2 m away that
  only other cameras show. In the demo that is 8 in 100, and 15 to 29 in 100 when two of its six videos are put one second off.
  Finding the time difference from the videos would help.
- **Few or badly spread pairs.** In drawn views with 8 pairs, each 3 pixels off, people are typically placed 0.14 m wrong, and 0.18 m
  when the pairs lie in a quarter of the picture. The command names a camera whose fit does not tell how people lean. Its people are
  placed under the middle of their box, typically 0.4 m wrong. A camera with a curved fit also places them there.
- **Robots and dummies.** The detector decides what a person is. In the demo it takes human-shaped robots for people.
- **Longer videos and live cameras** are untested. Results would help.

By design, it recognises nobody: somebody who leaves every camera's view and comes back has a new trail. The picture must have its
true shape, so correct a video that looks squeezed or stretched first. Measure `--scale` with care: one that is wrong by a third
hardly shows.
