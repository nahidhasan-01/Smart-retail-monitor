"""Reproduce the visually inspected, AI-assisted MERL pilot annotations.

Shelf boxes are individually drawn on a reference frame and matched locally
within each image. Held boxes are individually drawn, never inferred from
action labels. These are pilot labels, not independently verified ground truth.
"""
import json
from pathlib import Path
import cv2
from products import DEFAULT, check_box

# Pixel corners at native 920 x 680 resolution.
SHELF = []
for edges, top, bottom in [
    ([202,242,277,313,351,389,426,465,504],49,94),
    ([202,243,277,315,354,392,432,471,509],91,139),
    ([194,234,273,318,361,401,441,480,518],136,193),
]:
    SHELF.extend([a,top,b,bottom] for a,b in zip(edges,edges[1:]))
SHELF += [
    [543,40,615,94],[614,45,687,95],[685,48,752,81],
    [750,50,829,91],[828,55,900,101],[898,63,920,103],
    [686,80,760,112],[756,87,821,135],[813,98,876,143],
    [872,99,920,127],[542,92,615,157],[610,94,691,172],
    [678,109,760,180],[728,140,854,207],[854,129,920,184],
    [535,197,568,260],[568,190,609,260],[609,198,648,263],
    [648,199,671,264],[671,200,695,264],[695,200,716,264],
    [716,200,739,264],[739,203,762,265],[763,206,786,265],
    [786,206,809,265],[809,207,833,265],[833,207,856,265],
    [856,209,878,265],
    [362,282,420,305],[422,282,446,301],
    [458,282,482,303],[495,282,521,303],
]

# Hand-held visible product corners measured on half-size review images.
# A missing index means no clearly distinguishable held product was visible.
HELD = {
    3: [[310, 204, 339, 234]],
    4: [[309, 214, 340, 236]],
    6: [[277, 150, 312, 170]],
    7: [[164, 195, 186, 222]],
    9: [[164, 155, 187, 187]],
    10: [[162, 151, 186, 186]],
    12: [[291, 249, 315, 277], [308, 222, 337, 264]],
    13: [[331, 201, 352, 226], [314, 211, 338, 237]],
    14: [[215, 215, 233, 237], [216, 207, 230, 220]],
    15: [[214, 211, 237, 230]],
    18: [[150, 164, 168, 179]],
    19: [[145, 162, 159, 180]],
    20: [[174, 172, 194, 189]],
    22: [[246, 215, 259, 231]],
    23: [[307, 213, 323, 228]],
    24: [[299, 209, 315, 225]],
    25: [[318, 185, 350, 215], [310, 216, 326, 232]],
    26: [[304, 214, 323, 232]],
    27: [[303, 214, 323, 233], [325, 169, 342, 183]],
    28: [[303, 214, 323, 233], [324, 168, 342, 179]],
    29: [[335, 204, 346, 227]],
    30: [[331, 199, 345, 219], [360, 172, 378, 188]],
    35: [[405, 154, 417, 170]],
    36: [[279, 222, 292, 241]],
    37: [[188, 183, 203, 201]],
    38: [[202, 146, 224, 164]],
    41: [[172, 161, 183, 179]],
    42: [[159, 155, 172, 173]],
    43: [[163, 155, 176, 171]],
    44: [[165, 163, 179, 180]],
    45: [[166, 152, 179, 171], [127, 83, 149, 109]],
    46: [[165, 163, 179, 180], [150, 142, 178, 165]],
    47: [[165, 163, 180, 180], [103, 81, 127, 108]],
    50: [[188, 166, 200, 183]],
    51: [[189, 165, 201, 182]],
    52: [[207, 151, 219, 166]],
    53: [[201, 154, 218, 171]],
    54: [[191, 169, 205, 187]],
    55: [[284, 199, 299, 218]],
    56: [[280, 201, 295, 220]],
    57: [[292, 202, 305, 220]],
    58: [[321, 184, 335, 202], [383, 180, 408, 197]],
    59: [[322, 185, 335, 199], [368, 163, 382, 185]],
    60: [[193, 171, 205, 189], [201, 179, 213, 199]],
    61: [[190, 158, 202, 175], [198, 164, 211, 184], [210, 153, 233, 171]],
    62: [[188, 157, 200, 174], [196, 163, 208, 183], [208, 151, 231, 169]],
    66: [[324, 155, 345, 177]],
    67: [[381, 75, 404, 104]],
    70: [[330, 147, 339, 162]],
    71: [[337, 146, 346, 161]],
    73: [[310, 152, 328, 170]],
    74: [[278, 177, 316, 212]],
    77: [[210, 151, 225, 169]],
    78: [[207, 145, 221, 163], [190, 173, 205, 192]],
    79: [[163, 176, 176, 193]],
    81: [[168, 187, 188, 205]],
    82: [[214, 157, 224, 174]],
    83: [[213, 161, 222, 177], [193, 170, 200, 180]],
    84: [[141, 178, 159, 202]],
    85: [[231, 164, 247, 187]],
    86: [[234, 156, 253, 175]],
    87: [[322, 177, 334, 196]],
    88: [[290, 202, 303, 222]],
    89: [[290, 200, 309, 226], [329, 192, 342, 211]],
    90: [[265, 203, 278, 216]],
    91: [[264, 175, 283, 186]],
    92: [[238, 207, 253, 221]],
    94: [[219, 183, 238, 211], [238, 179, 260, 200]],
    100: [[325, 173, 337, 194]],
    101: [[318, 185, 329, 199]],
    102: [[328, 155, 338, 170], [316, 179, 325, 190]],
    103: [[353, 168, 366, 191]],
    104: [[317, 169, 329, 188]],
    105: [[317, 169, 329, 188]],
    106: [[328, 151, 340, 174], [315, 177, 324, 192]],
    107: [[315, 177, 324, 192]],
    108: [[217, 204, 228, 225]],
    109: [[224, 192, 234, 207]],
    110: [[188, 152, 197, 167]],
    111: [[195, 152, 205, 163], [202, 160, 211, 172]],
    114: [[258, 174, 280, 186]],
    115: [[260, 174, 282, 186]],
    118: [[306, 170, 318, 185]],
    119: [[285, 182, 299, 203]],
    120: [[282, 201, 296, 225]],
    121: [[313, 177, 325, 197], [359, 148, 374, 160]],
    122: [[248, 185, 264, 207]],
    124: [[89, 91, 113, 117]],
    125: [[155, 173, 163, 186], [164, 169, 184, 191]],
    126: [[156, 162, 164, 174]],
}

def main():
    records=json.loads((DEFAULT/'frames.json').read_text())
    references={j:cv2.imread(str(DEFAULT/records[j]['image'])) for j in (1,7,32,64,96)}
    audit=[]
    preview=Path('/tmp/product-review/annotated');preview.mkdir(exist_ok=True)
    for i,row in enumerate(records):
        image=cv2.imread(str(DEFAULT/row['image']))
        ref_index=1 if i<6 else 7 if i<32 else 32 if i<64 else 64 if i<96 else 96
        reference=references[ref_index]
        corners=[];scores=[]
        for number,(a,b,c,d) in enumerate(SHELF):
            if ref_index==7 and number==34:
                a,b,c,d=546,90,602,141
            # Match each individually boxed item only near its fixed shelf position.
            patch=reference[b:d,a:c]
            left,top=max(0,a-4),max(0,b-4)
            region=image[top:min(680,d+4),left:min(920,c+4)]
            score=cv2.matchTemplate(region,patch,cv2.TM_CCOEFF_NORMED)
            _,value,_,location=cv2.minMaxLoc(score)
            if value>=.75:
                x,y=left+location[0],top+location[1]
                corners.append([x,y,x+c-a,y+d-b]);scores.append(round(value,4))
        held=[[2*v for v in box] for box in HELD.get(i,[])]
        if i==68:
            # Only the top of this shelf bag remains visible between the hands.
            corners.append([762,140,817,162]);scores.append(None)
        if i==127:
            # This returned package is tilted outside its original shelf slot.
            corners.append([190,138,234,196]);scores.append(None)
        corners+=held
        boxes=[[(a+c)/1840,(b+d)/1360,(c-a)/920,(d-b)/680] for a,b,c,d in corners]
        for box in boxes:check_box(box)
        row['boxes']=boxes
        # Mark reviewed only after inspecting the rendered previews.
        row['reviewed']=False
        label=DEFAULT/'labels'/row['split']/(Path(row['image']).stem+'.txt')
        label.write_text(''.join('0 '+' '.join(f'{v:.10f}' for v in box)+'\n' for box in boxes))
        audit.append(dict(index=i,image=row['image'],shelf_boxes=len(scores),
                          held_boxes=len(held),shelf_match_scores=scores))
        for a,b,c,d in corners:cv2.rectangle(image,(a,b),(c,d),(0,255,0),1)
        for a,b,c,d in held:cv2.rectangle(image,(a,b),(c,d),(0,200,255),2)
        cv2.imwrite(str(preview/f'{i:03d}.jpg'),image)
    (DEFAULT/'frames.json').write_text(json.dumps(records,indent=2)+'\n')
    (DEFAULT/'annotation_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('Candidate annotations saved. Visual review required before training.')

if __name__=='__main__':main()
