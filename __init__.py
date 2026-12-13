# -*- coding: utf-8 -*-
"""ComfyUI nodes: line-art-guided independent stitches + spot PSD."""
import math
import os
import struct

import numpy as np
from PIL import Image, ImageDraw

try:
    import torch
except Exception:
    torch = None

try:
    import folder_paths
except Exception:
    folder_paths = None

import uuid

def label_regions(mask):
    h, w = mask.shape
    parent = []

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    rows, prev = [], []
    for y in range(h):
        row = mask[y]
        d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        cur = []
        for x0, x1 in zip(st, en):
            idx = len(parent)
            parent.append(idx)
            cur.append((int(x0), int(x1), idx))
        i = j = 0
        while i < len(prev) and j < len(cur):
            a0, a1, ai = prev[i]
            b0, b1, bi = cur[j]
            if a1 <= b0:
                i += 1
            elif b1 <= a0:
                j += 1
            else:
                union(ai, bi)
                if a1 < b1:
                    i += 1
                elif b1 < a1:
                    j += 1
                else:
                    i += 1
                    j += 1
        prev = cur
        rows.append(cur)
    labels = np.full((h, w), -1, dtype=np.int32)
    remap = {}
    for y, runs in enumerate(rows):
        for x0, x1, idx in runs:
            r = find(idx)
            k = remap.get(r)
            if k is None:
                k = len(remap)
                remap[r] = k
            labels[y, x0:x1] = k
    return labels, len(remap)


def pca_axes(mask):
    ys, xs = np.nonzero(mask)
    if xs.size < 10:
        return 45.0, 135.0
    x, y = xs - xs.mean(), ys - ys.mean()
    cov = np.array([[float((x * x).mean()), float((x * y).mean())],
                    [float((x * y).mean()), float((y * y).mean())]])
    vals, vecs = np.linalg.eigh(cov)
    v = vecs[:, int(np.argmax(vals))]
    major = float(np.degrees(np.arctan2(v[1], v[0])))
    return major, major + 90.0


def satin_zigzag(mask, mpp, spacing=0.5, max_width=8.0):
    major, minor = pca_axes(mask)
    ax, ay = math.cos(math.radians(major)), math.sin(math.radians(major))
    bx, by = math.cos(math.radians(minor)), math.sin(math.radians(minor))
    if np.count_nonzero(mask) < 20:
        return []
    yy0, xx0 = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    vgrid = xx0 * bx + yy0 * by
    v = vgrid[mask]
    vmin, vmax = float(v.min()), float(v.max())
    band = max(1.0, max_width / mpp)
    nband = max(1, int(math.ceil((vmax - vmin) / band)))
    out = []
    for kb in range(nband):
        v0 = vmin + kb * band
        v1 = v0 + band
        strip = mask & (vgrid >= v0) & (vgrid < v1) if nband > 1 else mask
        if np.count_nonzero(strip) < 30:
            continue
        yy, xx = np.nonzero(strip)
        u = xx * ax + yy * ay
        sm = xx * bx + yy * by
        umin, umax = float(u.min()), float(u.max())
        smin, smax = float(sm.min()), float(sm.max())
        step = min(0.5, max(0.25, 0.15 / mpp))
        for uu in np.arange(umin + 0.1, umax, spacing / mpp):
            ss = np.arange(smin - 0.5, smax + 0.5, step)
            px = ax * uu + bx * ss
            py = ay * uu + by * ss
            xi = np.round(px).astype(np.int32)
            yi = np.round(py).astype(np.int32)
            valid = (xi >= 0) & (xi < mask.shape[1]) & (yi >= 0) & (yi < mask.shape[0])
            inside = np.zeros(ss.shape, dtype=bool)
            inside[valid] = strip[yi[valid], xi[valid]]
            d = np.diff(np.concatenate(([0], inside.astype(np.int8), [0])))
            for a0, a1 in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
                s0, s1 = ss[a0], ss[a1 - 1]
                if s1 - s0 < 0.25 / mpp:
                    continue
                p0 = (ax * uu + bx * s0, ay * uu + by * s0)
                p1 = (ax * uu + bx * s1, ay * uu + by * s1)
                out.append([p0,p1])
    return out


def to_np(img):
    if torch is not None and torch.is_tensor(img):
        a = img.detach().cpu().numpy()
    else:
        a = np.asarray(img)
    if a.ndim == 4:
        if len(a)!=1: raise ValueError("Use one image at a time")
        a = a[0]
    return np.rint(np.clip(a * 255.0, 0, 255)).astype(np.uint8)


def to_image(a):
    if torch is None:
        raise RuntimeError("ComfyUI torch not available")
    t = torch.from_numpy(a.astype(np.float32) / 255.0)
    if t.ndim == 3:
        t = t.unsqueeze(0)
    return t


def write_spot_psd(path, rgb, alpha):
    h,w = alpha.shape
    if rgb.shape != (h,w,3) or max(w,h)>30000:
        raise ValueError("PSD requires matching RGB and mask up to 30000 px")
    def pack(fmt,*args):
        return struct.pack(">"+fmt,*args)
    def block(data):
        return pack("I",len(data))+data
    def resource(key,data):
        return b"8BIM"+pack("HH",key,0)+block(data)+bytes(len(data)%2)
    resources = (resource(1006,b"\x0aEMBROIDERY")+
                 resource(1053,pack("I",4))+
                 resource(1077,pack("I6HB",1,0,0,0,0,0,100,2)))
    channels = b"".join(pack("hI",i,h*w+2) for i in range(3))
    extra = bytes(8)+b"\x08original"+bytes(3)
    record = (pack("4iH",0,0,h,w,3)+channels+b"8BIMnorm"+
              bytes([255,0,0,0])+block(extra))
    planes = [rgb[:,:,i].tobytes() for i in range(3)]
    layers = pack("h",1)+record+b"".join(bytes(2)+x for x in planes)
    with open(path,"xb") as f:
        f.write(b"8BPS"+pack("H6xHIIHH",1,4,h,w,8,3)+bytes(4)+block(resources))
        f.write(block(block(layers+bytes(len(layers)%2))+bytes(4)))
        f.write(bytes(2))
        for data in planes:
            f.write(data)
        f.write((255-alpha).tobytes())


class ThreadEmbroideryStitch:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "line_art": ("IMAGE",),
            "original": ("IMAGE",),
            "threshold": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 0.99, "step": 0.01}),
            "spacing_mm": ("FLOAT", {"default": 0.5, "min": 0.2, "max": 2.0, "step": 0.05}),
            "thread_mm": ("FLOAT", {"default": 0.3, "min": 0.1, "max": 1.0, "step": 0.05}),
            "max_width_mm": ("FLOAT", {"default": 8.0, "min": 2.0, "max": 20.0, "step": 0.5}),
            "skip_light": ("FLOAT", {"default": 0.82, "min": 0.5, "max": 0.99, "step": 0.01}),
            "size_mm": ("FLOAT", {"default": 200.0, "min": 20.0, "max": 2000.0, "step": 10.0}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "MASK")
    RETURN_NAMES = ("preview", "spot", "line")
    FUNCTION = "run"
    CATEGORY = "thread_embroidery"

    def run(self, line_art, original, threshold, spacing_mm, thread_mm,
            max_width_mm, skip_light, size_mm):
        orig = to_np(original)
        line_img = Image.fromarray(to_np(line_art)).convert("L")
        if line_img.size != (orig.shape[1], orig.shape[0]):
            line_img = line_img.resize((orig.shape[1], orig.shape[0]), Image.Resampling.LANCZOS)
        line = np.array(line_img) < int(threshold * 255)
        h, w = line.shape
        mpp = size_mm / max(w, h)
        free = ~line
        lab, n = label_regions(free)
        cnt = np.bincount(lab[lab >= 0].ravel(), minlength=n)
        canvas = Image.new("L", (w, h), 0)
        tw = max(1, int(round(thread_mm / mpp)))
        for i in range(n):
            if cnt[i] < 300:
                continue
            ys, xs = np.nonzero(lab == i)
            if xs.min() <= 1 or ys.min() <= 1 or xs.max() >= w - 2 or ys.max() >= h - 2:
                continue
            x0,y0 = xs.min(),ys.min()
            region = lab == i
            mean = orig[region].mean(0)
            lum = float(np.dot(mean, (0.299, 0.587, 0.114)) / 255.0)
            if lum > skip_light:
                continue
            local = region[y0:ys.max()+1,x0:xs.max()+1]
            tile = Image.new("L",local.shape[::-1],0)
            pen = ImageDraw.Draw(tile)
            for pair in satin_zigzag(local,mpp,spacing_mm,max_width_mm):
                pen.line([(round(x),round(y)) for x,y in pair],fill=255,width=tw)
            # Clip strokes to the source component, including interior holes.
            ink = Image.fromarray(np.where(local,np.asarray(tile),0).astype(np.uint8))
            canvas.paste(255,(int(x0),int(y0),int(xs.max()+1),int(ys.max()+1)),ink)
        alpha = np.maximum(np.array(canvas), (line * 255).astype(np.uint8))
        a = (alpha.astype(np.float32) / 255.0)[:, :, None]
        black = np.zeros_like(orig, dtype=np.float32)
        preview = (orig.astype(np.float32) * (1 - a) + black * a).astype(np.uint8)
        return (to_image(preview),
                torch.from_numpy((alpha.astype(np.float32) / 255.0)[None, ...]),
                torch.from_numpy(line.astype(np.float32)[None, ...]))


class SaveSpotPSD:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "original": ("IMAGE",),
            "spot": ("MASK",),
            "filename_prefix": ("STRING", {"default": "thread_embroidery/psd"}),
        }}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "thread_embroidery"

    def run(self, original, spot, filename_prefix):
        rgb = to_np(original)
        alpha = np.clip(spot.detach().cpu().numpy()[0] * 255, 0, 255).astype(np.uint8)
        base = folder_paths.get_output_directory() if folder_paths else "output"
        if alpha.shape != rgb.shape[:2]:
            raise ValueError("Spot mask must match original dimensions")
        base = os.path.realpath(base)
        path = os.path.realpath(os.path.join(base, filename_prefix+"_"+uuid.uuid4().hex+".psd"))
        if os.path.commonpath([base,path]) != base:
            raise ValueError("Invalid output prefix")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_spot_psd(path, rgb, alpha)
        return (path,)


class AutoThreadEmbroidery(ThreadEmbroideryStitch):
    @classmethod
    def INPUT_TYPES(cls):
        fields = super().INPUT_TYPES()["required"]
        del fields["line_art"]
        fields["edge_strength"] = ("INT", {"default":32,"min":1,"max":255})
        return {"required":fields}

    def run(self, original, edge_strength, **kwargs):
        from PIL import ImageFilter
        gray = Image.fromarray(to_np(original)).convert("L")
        smooth = gray.filter(ImageFilter.GaussianBlur(max(1,max(gray.size)/1200)))
        edges = smooth.filter(ImageFilter.FIND_EDGES)
        ImageDraw.Draw(edges).rectangle((0,0,gray.width-1,gray.height-1),outline=0)
        ink = edges.point(lambda x: 0 if x >= edge_strength else 255)
        line = ink.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
        return super().run(to_image(np.array(line.convert("RGB"))),original,**kwargs)


NODE_CLASS_MAPPINGS = {
    "AutoThreadEmbroidery": AutoThreadEmbroidery,
    "ThreadEmbroideryStitch": ThreadEmbroideryStitch,
    "SaveSpotPSD": SaveSpotPSD,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoThreadEmbroidery":"Auto Thread Embroidery",
    "ThreadEmbroideryStitch": "Thread Embroidery Stitch",
    "SaveSpotPSD": "Save PSD + Spot Channel",
}
