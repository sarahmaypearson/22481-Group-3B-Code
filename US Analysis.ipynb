from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import struct

DATA_DIR = Path.cwd()  # Place the seven .dcm files in the same folder as this notebook
FILES = sorted(DATA_DIR.glob('3B_*.dcm'))
if len(FILES) != 7:
    # Helpful when running in the original uploaded environment
    FILES = sorted(Path('/mnt/data').glob('3B_*.dcm'))
assert len(FILES) == 7, f'Expected 7 ultrasound DICOM files, found {len(FILES)} in {DATA_DIR}'

def dicom_tag_bytes(data, group, element):
    tag = struct.pack('<HH', group, element)
    at = data.find(tag, 132)
    if at < 0: raise ValueError(f'Missing tag {group:04x},{element:04x}')
    vr = data[at+4:at+6]
    if vr in (b'OB',b'OW',b'OF',b'SQ',b'UT',b'UN',b'OD',b'OL',b'UC',b'UR'):
        length = struct.unpack_from('<I',data,at+8)[0]; start=at+12
    else:
        length = struct.unpack_from('<H',data,at+6)[0]; start=at+8
    return data[start:start+length]

def read_ul(path):
    try:
        import pydicom
        ds = pydicom.dcmread(str(path))
        im = ds.pixel_array
        if im.ndim != 2: raise ValueError('Expected one grayscale frame')
        return im.astype(np.float64), {'rows':ds.Rows,'cols':ds.Columns,'photometric':ds.PhotometricInterpretation,'source':'pydicom'}
    except ImportError:
        b=Path(path).read_bytes()
        if b[128:132] != b'DICM': raise ValueError('Not a Part 10 DICOM file')
        rows=struct.unpack('<H',dicom_tag_bytes(b,0x0028,0x0010))[0]
        cols=struct.unpack('<H',dicom_tag_bytes(b,0x0028,0x0011))[0]
        bits=struct.unpack('<H',dicom_tag_bytes(b,0x0028,0x0100))[0]
        photo=dicom_tag_bytes(b,0x0028,0x0004).decode('ascii').strip()
        if bits != 8 or photo != 'MONOCHROME2': raise ValueError('Fallback only supports 8-bit MONOCHROME2')
        pixels=dicom_tag_bytes(b,0x7fe0,0x0010)
        if len(pixels) != rows*cols: raise ValueError('Pixel length mismatch; compressed or multiframe DICOM? Install pydicom.')
        return np.frombuffer(pixels,dtype=np.uint8).reshape(rows,cols).astype(float), {'rows':rows,'cols':cols,'photometric':photo,'source':'minimal parser'}

images={p.name.split('(')[0]:read_ul(p)[0] for p in FILES}
metadata={p.name.split('(')[0]:read_ul(p)[1] for p in FILES}
print('Loaded:',list(images))
print('Image metadata:',metadata)
fig,axes=plt.subplots(3,3,figsize=(14,11))
for ax,(name,img) in zip(axes.flat,images.items()):
    ax.imshow(img,cmap='gray',vmin=0,vmax=255);ax.set_title(name);ax.axis('off')
for ax in list(axes.flat)[len(images):]:ax.axis('off')
fig.suptitle('Original ultrasound DICOM images (displayed grayscale)',fontsize=15)
plt.tight_layout();plt.show()



import numpy as np
import matplotlib.pyplot as plt
import pydicom
from pathlib import Path

# Find dine ultralydsbilleder
files = sorted(Path.cwd().glob("3B_*.dcm"))

# Foreløbige målepunkter: (x1, y1, x2, y2)
# Juster punkterne, så de rammer citronskivens
# øverste og nederste overflade.
measurements = {
    "3B_01": (500, 190, 500, 320),
    "3B_02": (500, 190, 500, 320)
}

def get_cm_per_pixel(ds, x, y):
    """Find lodret kalibrering i DICOM."""
    regions = getattr(ds, "SequenceOfUltrasoundRegions", [])

    for region in regions:
        if not (
            region.RegionLocationMinX0 <= x <= region.RegionLocationMaxX1
            and region.RegionLocationMinY0 <= y <= region.RegionLocationMaxY1
        ):
            continue

        # 3 = centimeter
        if getattr(region, "PhysicalUnitsYDirection", None) == 3:
            return abs(float(region.PhysicalDeltaY))

    return None

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, name in zip(axes, measurements):

    matches = [p for p in files if p.name.startswith(name)]

    if not matches:
        raise FileNotFoundError(f"Missing DICOM: {name}")

    ds = pydicom.dcmread(str(matches[0]))
    img = ds.pixel_array

    x1, y1, x2, y2 = measurements[name]

    # Lodret tykkelse i pixels
    thickness_px = abs(y2 - y1)

    # Hent fysisk kalibrering
    cm_per_pixel = get_cm_per_pixel(
        ds, x1, (y1 + y2) / 2
    )

    if cm_per_pixel is not None:
        thickness_cm = thickness_px * cm_per_pixel
        label = f"{thickness_cm:.2f} cm"
    else:
        label = f"{thickness_px:.0f} pixels"
        print(f"{name}: cm calibration unavailable")

    # Vis billedet
    ax.imshow(img, cmap="gray")

    # Rød målelinje
    ax.plot(
        [x1, x2], [y1, y2],
        color="red", linewidth=2
    )

    # Endepunkter
    ax.scatter(
        [x1, x2], [y1, y2],
        color="red", s=35
    )

    # Måleresultat
    ax.text(
        x1 + 15, (y1 + y2) / 2,
        label,
        color="red",
        fontsize=12,
        fontweight="bold"
    )

    ax.set_title("Object 1", fontweight="bold")
    ax.axis("off")

    print(f"{name}: Thickness = {label}")

plt.tight_layout()
plt.savefig("Lemon_slice_thickness.png", dpi=300)
plt.show()



import pydicom
from pathlib import Path

for name in ["3B_01", "3B_02"]:
    files = list(Path.cwd().glob(f"{name}*.dcm"))

    if not files:
        print(f"{name}: DICOM-fil ikke fundet")
        continue

    ds = pydicom.dcmread(str(files[0]))

    print(f"\n--- {name} ---")

    regions = getattr(
        ds, "SequenceOfUltrasoundRegions", []
    )

    if not regions:
        print("Ingen ultrasound-kalibrering fundet")
        continue

    for i, r in enumerate(regions):
        print(f"Region {i+1}")
        print("Physical Delta X:",
              getattr(r, "PhysicalDeltaX", None))
        print("Physical Delta Y:",
              getattr(r, "PhysicalDeltaY", None))
        print("Units X:",
              getattr(r, "PhysicalUnitsXDirection", None))
        print("Units Y:",
              getattr(r, "PhysicalUnitsYDirection", None))
        print("Region bounds:",
              getattr(r, "RegionLocationMinX0", None),
              getattr(r, "RegionLocationMinY0", None),
              getattr(r, "RegionLocationMaxX1", None),
              getattr(r, "RegionLocationMaxY1", None))


import numpy as np
import matplotlib.pyplot as plt
import pydicom
from pathlib import Path

files = sorted(Path.cwd().glob("3B_*.dcm"))

# To punkter på tværs af den hvide kant
# Foreløbige koordinater – skal kontrolleres
measurements = {
    "3B_03": (570, 215, 570, 231)
}

fig, ax = plt.subplots(figsize=(10, 7))

for name, (x1, y1, x2, y2) in measurements.items():

    matches = [p for p in files if p.name.startswith(name)]
    if not matches:
        raise FileNotFoundError(name)

    ds = pydicom.dcmread(str(matches[0]))
    img = ds.pixel_array

    # DICOM-kalibrering
    cm_x = cm_y = None

    for r in getattr(ds, "SequenceOfUltrasoundRegions", []):
        if (r.PhysicalUnitsXDirection == 3
            and r.PhysicalUnitsYDirection == 3
            and all(
                r.RegionLocationMinX0 <= x <= r.RegionLocationMaxX1
                and r.RegionLocationMinY0 <= y <= r.RegionLocationMaxY1
                for x, y in [(x1, y1), (x2, y2)]
            )):
            cm_x = abs(float(r.PhysicalDeltaX))
            cm_y = abs(float(r.PhysicalDeltaY))
            break

    if cm_x is None:
        raise ValueError("No valid DICOM calibration")

    thickness_cm = np.hypot(
        (x2-x1)*cm_x,
        (y2-y1)*cm_y
    )

    ax.imshow(img, cmap="gray")
    ax.plot([x1,x2], [y1,y2], color="red", linewidth=2)
    ax.scatter([x1,x2], [y1,y2], color="red", s=20)

    ax.text(
        x1 + 20, (y1+y2)/2,
        f"{thickness_cm:.2f} cm",
        color="red",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_title("Object 2",
                 fontweight="bold")
    ax.axis("off")

    print(f"{name}: Bright rim thickness = {thickness_cm:.3f} cm")

plt.tight_layout()
plt.savefig("Walnut_shell_thickness.png", dpi=300)
plt.show()


from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pydicom

# Find DICOM-filer
files = sorted(Path.cwd().glob("3B_*.dcm"))

# Målepunkter: (x1, y1, x2, y2)
# Foreløbige koordinater - skal kontrolleres på billederne
measurements = {
    "3B_05": {
        "Diameter": (260, 520, 610, 520)
    },
    "3B_07": {
        "Length": (291, 561, 789, 518)
    }
}

fig, axes = plt.subplots(1, 2, figsize=(15, 7))

for ax, (name, measures) in zip(axes, measurements.items()):

    matches = [p for p in files if p.name.startswith(name)]

    if not matches:
        raise FileNotFoundError(f"Missing DICOM: {name}")

    ds = pydicom.dcmread(str(matches[0]))
    img = ds.pixel_array

    # DICOM pixel spacing (mm/pixel)
    regions = ds.SequenceOfUltrasoundRegions
    region = regions[0]

    dx = float(region.PhysicalDeltaX)
    dy = float(region.PhysicalDeltaY)

    if int(region.PhysicalUnitsXDirection) != 3 or \
       int(region.PhysicalUnitsYDirection) != 3:
        raise ValueError("Expected DICOM units in cm")

    ax.imshow(img, cmap="gray")

    for label, (x1, y1, x2, y2) in measures.items():

        # Afstand i cm
        distance_cm = np.sqrt(
            ((x2 - x1) * dx)**2 +
            ((y2 - y1) * dy)**2
        )

        ax.plot(
            [x1, x2], [y1, y2],
            color="red", linewidth=2.5,
            marker="o", markersize=5
        )

        
    # Placér måleteksterne, så de ikke overlapper
    if label == "diameter":
        text_x = (x1 + x2) / 2
        text_y = min(y1, y2) - 35
        ha = "center"

    elif label == "length":
        text_x = (x1 + x2) / 2 + 35
        text_y = (y1 + y2) / 2
        ha = "left"

    ax.text(
        text_x,
        text_y,
        f"{label.capitalize()}: {distance_cm:.2f} cm",
        color="red",
        fontsize=11,
        fontweight="bold",
        ha=ha,
        va="center",
        bbox=dict(
            facecolor="black",
            alpha=0.75,
            edgecolor="none",
            pad=3
        )
    )

    print(f"{name} - {label}: {distance_cm:.2f} cm")

    ax.set_title("Grape", fontweight="bold", fontsize=15)
    ax.axis("off")

plt.tight_layout()
plt.savefig("Grape_measurements.png", dpi=300, bbox_inches="tight")
plt.show()

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pydicom

# Find DICOM-filer
files = sorted(Path.cwd().glob("3B_*.dcm"))

# Målepunkter: (x1, y1, x2, y2)
measurements = {
    "3B_05": {
        "Diameter": (260, 520, 610, 520)
    },
    "3B_07": {
        "Length": (291, 561, 789, 518)
    }
}

fig, axes = plt.subplots(1, 2, figsize=(15, 7))

for ax, (name, measures) in zip(axes, measurements.items()):

    matches = [p for p in files if p.name.startswith(name)]

    if not matches:
        raise FileNotFoundError(f"Missing DICOM: {name}")

    ds = pydicom.dcmread(str(matches[0]))
    img = ds.pixel_array

    # DICOM pixel spacing (cm/pixel)
    regions = ds.SequenceOfUltrasoundRegions
    region = regions[0]

    dx = float(region.PhysicalDeltaX)
    dy = float(region.PhysicalDeltaY)

    if int(region.PhysicalUnitsXDirection) != 3 or \
       int(region.PhysicalUnitsYDirection) != 3:
        raise ValueError("Expected DICOM units in cm")

    ax.imshow(img, cmap="gray")

    for label, (x1, y1, x2, y2) in measures.items():

        # Afstand i cm
        distance_cm = np.sqrt(
            ((x2 - x1) * dx)**2 +
            ((y2 - y1) * dy)**2
        )

        ax.plot(
            [x1, x2], [y1, y2],
            color="red", linewidth=2.5,
            marker="o", markersize=5
        )

        # Placering af måletekster
        if label == "Diameter":
            text_x = (x1 + x2) / 2
            text_y = min(y1, y2) - 35
            ha = "center"

        elif label == "Length":
            text_x = (x1 + x2) / 2 + 35
            text_y = (y1 + y2) / 2
            ha = "left"

        ax.text(
            text_x,
            text_y,
            f"{label}: {distance_cm:.2f} cm",
            color="red",
            fontsize=11,
            fontweight="bold",
            ha=ha,
            va="center",
            bbox=dict(
                facecolor="black",
                alpha=0.75,
                edgecolor="none",
                pad=3
            )
        )

        print(f"{name} - {label}: {distance_cm:.2f} cm")

    ax.set_title("Object 3", fontweight="bold", fontsize=15)
    ax.axis("off")

plt.tight_layout()
plt.savefig("Grape_measurements.png", dpi=300, bbox_inches="tight")
plt.show()
