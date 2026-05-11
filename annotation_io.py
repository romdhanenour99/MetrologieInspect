"""
annotation_io.py — Import / Export des annotations
Formats supportés : YOLO-OBB, YOLO-HBB, COCO JSON, VOC XML
"""

import json
import xml.etree.ElementTree as ET
import cv2
import numpy as np


class AnnotationIO:

    # ── EXPORT ───────────────────────────────────────────────────

    @staticmethod
    def export_yolo_obb(segs, W, H, path):
        lines = []
        for s in segs:
            sh = s.get("shape","rect")
            if sh=="rect":
                x,y,w,h=s["box"]
                x1,y1=x/W,y/H; x2,y2=(x+w)/W,y/H
                x3,y3=(x+w)/W,(y+h)/H; x4,y4=x/W,(y+h)/H
            elif sh=="circle":
                cx,cy,r=s["cx"],s["cy"],s["r"]
                x1,y1=(cx-r)/W,(cy-r)/H; x2,y2=(cx+r)/W,(cy-r)/H
                x3,y3=(cx+r)/W,(cy+r)/H; x4,y4=(cx-r)/W,(cy+r)/H
            elif sh=="polygon":
                pts=np.array(s["points"]); x,y,w,h=cv2.boundingRect(pts.astype(np.int32))
                x1,y1=x/W,y/H; x2,y2=(x+w)/W,y/H
                x3,y3=(x+w)/W,(y+h)/H; x4,y4=x/W,(y+h)/H
            else: continue
            lines.append(f"0 {x1:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {x3:.6f} {y3:.6f} {x4:.6f} {y4:.6f}")
        with open(path,"w",encoding="utf-8") as f: f.write("\n".join(lines))
        return len(lines)

    @staticmethod
    def export_yolo_hbb(segs, W, H, path):
        lines = []
        for s in segs:
            sh=s.get("shape","rect")
            if sh=="rect": x,y,w,h=s["box"]
            elif sh=="circle": x=s["cx"]-s["r"]; y=s["cy"]-s["r"]; w=h=s["r"]*2
            elif sh=="polygon":
                pts=np.array(s["points"]); x,y,w,h=cv2.boundingRect(pts.astype(np.int32))
            else: continue
            lines.append(f"0 {(x+w/2)/W:.6f} {(y+h/2)/H:.6f} {w/W:.6f} {h/H:.6f}")
        with open(path,"w",encoding="utf-8") as f: f.write("\n".join(lines))
        return len(lines)

    @staticmethod
    def export_coco(segs, W, H, path, img_filename="image.png"):
        images=[{"id":1,"file_name":img_filename,"width":W,"height":H}]
        categories=[{"id":0,"name":"segment","supercategory":"none"}]
        annotations=[]
        for i,s in enumerate(segs):
            sh=s.get("shape","rect")
            if sh=="rect": x,y,w,h=s["box"]
            elif sh=="circle": x=s["cx"]-s["r"]; y=s["cy"]-s["r"]; w=h=s["r"]*2
            elif sh=="polygon":
                pts=np.array(s["points"]); x,y,w,h=cv2.boundingRect(pts.astype(np.int32))
            else: continue
            ann={"id":i+1,"image_id":1,"category_id":0,
                 "bbox":[int(x),int(y),int(w),int(h)],"area":int(w*h),
                 "iscrowd":0,"segmentation":[],"attributes":{"label":s["name"]}}
            if sh=="polygon":
                ann["segmentation"]=[[coord for pt in s["points"] for coord in pt]]
            annotations.append(ann)
        with open(path,"w",encoding="utf-8") as f:
            json.dump({"images":images,"categories":categories,"annotations":annotations},f,indent=2,ensure_ascii=False)
        return len(annotations)

    @staticmethod
    def export_voc(segs, W, H, path, img_filename="image.png"):
        root=ET.Element("annotation")
        ET.SubElement(root,"folder").text="images"
        ET.SubElement(root,"filename").text=img_filename
        sz=ET.SubElement(root,"size")
        ET.SubElement(sz,"width").text=str(W)
        ET.SubElement(sz,"height").text=str(H)
        ET.SubElement(sz,"depth").text="3"
        count=0
        for s in segs:
            sh=s.get("shape","rect")
            if sh=="rect": x,y,w,h=s["box"]
            elif sh=="circle": x=s["cx"]-s["r"]; y=s["cy"]-s["r"]; w=h=s["r"]*2
            elif sh=="polygon":
                pts=np.array(s["points"]); x,y,w,h=cv2.boundingRect(pts.astype(np.int32))
            else: continue
            obj=ET.SubElement(root,"object")
            ET.SubElement(obj,"name").text=s["name"]
            ET.SubElement(obj,"pose").text="Unspecified"
            ET.SubElement(obj,"truncated").text="0"
            ET.SubElement(obj,"difficult").text="0"
            bb=ET.SubElement(obj,"bndbox")
            ET.SubElement(bb,"xmin").text=str(int(x)); ET.SubElement(bb,"ymin").text=str(int(y))
            ET.SubElement(bb,"xmax").text=str(int(x+w)); ET.SubElement(bb,"ymax").text=str(int(y+h))
            count+=1
        tree=ET.ElementTree(root); ET.indent(tree,space="  ")
        tree.write(path,encoding="utf-8",xml_declaration=True)
        return count

    # ── IMPORT ───────────────────────────────────────────────────

    @staticmethod
    def import_yolo_obb(path, W, H):
        segs=[]
        with open(path,"r") as f:
            for line in f:
                parts=line.strip().split()
                if len(parts)<9: continue
                coords=[float(p) for p in parts[1:9]]
                xs=[coords[i]*W for i in range(0,8,2)]; ys=[coords[i]*H for i in range(1,8,2)]
                segs.append({"name":f"seg_{len(segs):02d}","shape":"rect",
                              "box":[int(min(xs)),int(min(ys)),int(max(xs)-min(xs)),int(max(ys)-min(ys))],
                              "status":True,"score":1.0})
        return segs

    @staticmethod
    def import_yolo_hbb(path, W, H):
        segs=[]
        with open(path,"r") as f:
            for line in f:
                parts=line.strip().split()
                if len(parts)<5: continue
                cx,cy,nw,nh=[float(p) for p in parts[1:5]]
                w,h=int(nw*W),int(nh*H); x,y=int(cx*W-w/2),int(cy*H-h/2)
                segs.append({"name":f"seg_{len(segs):02d}","shape":"rect",
                              "box":[x,y,w,h],"status":True,"score":1.0})
        return segs

    @staticmethod
    def import_coco(path, W, H):
        segs=[]
        with open(path,"r",encoding="utf-8") as f: data=json.load(f)
        for ann in data.get("annotations",[]):
            lbl=ann.get("attributes",{}).get("label",f"seg_{ann.get('id','?')}")
            x,y,w,h=[int(v) for v in ann["bbox"]]
            if ann.get("segmentation") and ann["segmentation"]:
                flat=ann["segmentation"][0]
                pts=[[int(flat[i]),int(flat[i+1])] for i in range(0,len(flat),2)]
                segs.append({"name":lbl,"shape":"polygon","points":pts,"status":True,"score":1.0})
            else:
                segs.append({"name":lbl,"shape":"rect","box":[x,y,w,h],"status":True,"score":1.0})
        return segs

    @staticmethod
    def import_voc(path, W, H):
        segs=[]
        for obj in ET.parse(path).getroot().findall("object"):
            name=obj.findtext("name","seg"); bb=obj.find("bndbox")
            if bb is None: continue
            xmin=int(float(bb.findtext("xmin",0))); ymin=int(float(bb.findtext("ymin",0)))
            xmax=int(float(bb.findtext("xmax",0))); ymax=int(float(bb.findtext("ymax",0)))
            segs.append({"name":name,"shape":"rect","box":[xmin,ymin,xmax-xmin,ymax-ymin],
                         "status":True,"score":1.0})
        return segs
