# Database

This directory contains the face embedding database used by the Smart Attendance System.

## Contents

```
database/
├── build_db.py      # Generate face embeddings from registered face images
├── README.md
└── face_db.npy      # Generated face embedding database (not included)
```

## Description

The file `face_db.npy` stores the face embeddings of all registered users. Each embedding is extracted using the InsightFace (Buffalo_L) face recognition model and is later used for identity matching during real-time attendance.

For privacy and repository size considerations, `face_db.npy` is **not included** in this repository.

## Generate the Database

1. Place the registered face images into the dataset directory.
2. Run the following command:

```bash
python database/build_db.py
```

After execution, a new file named `face_db.npy` will be generated automatically.

## Notes

- The generated database should not be committed to GitHub.
- Rebuild the database whenever new users are added or existing face images are updated.
- Ensure that the same face recognition model is used during both database generation and inference.