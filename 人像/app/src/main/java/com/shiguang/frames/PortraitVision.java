package com.shiguang.frames;

import android.content.res.AssetManager;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

/** Runs bundled YuNet and Progressive Teacher models on a single worker thread. */
final class PortraitVision implements AutoCloseable {
    private static final int DETECTOR = 640, ALIGNED = 112;
    // The five reference points used in the expression model's training alignment.
    private static final float[] TEMPLATE = {38.2946f,51.6963f, 73.5318f,51.5014f, 56.0252f,71.7366f,
            41.5493f,92.3655f, 70.7299f,92.2041f};
    private final OrtEnvironment env = OrtEnvironment.getEnvironment();
    private final OrtSession detector, expression;
    private final Bitmap square = Bitmap.createBitmap(DETECTOR, DETECTOR, Bitmap.Config.ARGB_8888);
    private final Canvas canvas = new Canvas(square);
    private final Paint paint = new Paint(Paint.FILTER_BITMAP_FLAG);
    private final int[] detectorPixels = new int[DETECTOR * DETECTOR];
    private final float[] detectorInput = new float[3 * DETECTOR * DETECTOR];
    private final float[] expressionInput = new float[3 * ALIGNED * ALIGNED];
    private final FloatBuffer detectorData = buffer(detectorInput.length);
    private final FloatBuffer expressionData = buffer(expressionInput.length);
    private final int[] alignedPixels = new int[ALIGNED * ALIGNED];

    PortraitVision(AssetManager assets) throws IOException, OrtException {
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            options.setIntraOpNumThreads(Math.min(4, Math.max(2, Runtime.getRuntime().availableProcessors() / 2)));
            options.setInterOpNumThreads(1);
            detector = env.createSession(read(assets, "yunet.onnx"), options);
            try {
                expression = env.createSession(read(assets, "expression.onnx"), options);
            } catch (OrtException | IOException e) {
                detector.close();
                throw e;
            }
        }
    }

    static final class Image {
        final int width, height;
        final int[] pixels;
        Image(Bitmap bmp) {
            width = bmp.getWidth(); height = bmp.getHeight();
            pixels = new int[width * height];
            bmp.getPixels(pixels, 0, width, 0, 0, width, height);
        }
        int at(int x, int y) {
            return pixels[clampIndex(y, height) * width + clampIndex(x, width)];
        }
        int sample(float x, float y) {
            int x0 = (int)Math.floor(x), y0 = (int)Math.floor(y);
            float dx = x-x0, dy = y-y0;
            int p00 = at(x0,y0), p10 = at(x0+1,y0), p01 = at(x0,y0+1), p11 = at(x0+1,y0+1);
            int pixel = 0xff000000;
            for (int bits = 0; bits <= 16; bits += 8) {
                float top = channel(p00,bits)*(1-dx) + channel(p10,bits)*dx;
                float bottom = channel(p01,bits)*(1-dx) + channel(p11,bits)*dx;
                pixel |= Math.round(top*(1-dy) + bottom*dy) << bits;
            }
            return pixel;
        }
    }

    static final class Face {
        final float x, y, width, height, confidence;
        final float[] points;
        Face(float x, float y, float width, float height, float confidence, float[] points) {
            this.x=x; this.y=y; this.width=width; this.height=height;
            this.confidence=confidence; this.points=points;
        }
        boolean contains(float tx, float ty) {
            return tx >= x && tx <= x+width && ty >= y && ty <= y+height;
        }
        float iou(Face b) {
            float w = Math.max(0, Math.min(x+width,b.x+b.width) - Math.max(x,b.x));
            float h = Math.max(0, Math.min(y+height,b.y+b.height) - Math.max(y,b.y));
            return w*h / Math.max(1, width*height + b.width*b.height - w*h);
        }
    }

    List<Face> faces(Bitmap image) throws OrtException {
        int width = image.getWidth(), height = image.getHeight();
        float scale = (float)DETECTOR / Math.max(width, height);
        float dx = (DETECTOR-width*scale)/2, dy=(DETECTOR-height*scale)/2;
        canvas.drawColor(Color.BLACK);
        canvas.drawBitmap(image, null, new RectF(dx,dy,dx+width*scale,dy+height*scale), paint);
        square.getPixels(detectorPixels,0,DETECTOR,0,0,DETECTOR,DETECTOR);
        int n=detectorPixels.length;
        for (int i=0;i<n;i++) {
            int px=detectorPixels[i];
            detectorInput[i]=px&255;
            detectorInput[i+n]=(px>>8)&255;
            detectorInput[i+2*n]=(px>>16)&255;
        }
        ArrayList<Face> hits=new ArrayList<>();
        try (OnnxTensor input=tensor(detectorData,detectorInput,DETECTOR);
             OrtSession.Result result=detector.run(Collections.singletonMap("input",input))) {
            for (int stride : new int[]{8,16,32}) {
                int cols = DETECTOR/stride;
                FloatBuffer cls=output(result,"cls_"+stride), obj=output(result,"obj_"+stride);
                FloatBuffer boxes=output(result,"bbox_"+stride), points=output(result,"kps_"+stride);
                for (int i=0;i<cols*cols;i++) {
                    float score=(float)Math.sqrt(clamp(cls.get(i))*clamp(obj.get(i)));
                    if (score < .68f) continue;
                    int col=i%cols,row=i/cols;
                    float w=(float)Math.exp(boxes.get(4*i+2))*stride/scale;
                    float h=(float)Math.exp(boxes.get(4*i+3))*stride/scale;
                    float cx=((col+boxes.get(4*i))*stride-dx)/scale;
                    float cy=((row+boxes.get(4*i+1))*stride-dy)/scale;
                    if (cx<0 || cy<0 || cx>=width || cy>=height || w<7 || h<7) continue;
                    float[] kp=new float[10];
                    for (int j=0;j<10;j+=2) {
                        kp[j]=((col+points.get(i*10+j))*stride-dx)/scale;
                        kp[j+1]=((row+points.get(i*10+j+1))*stride-dy)/scale;
                    }
                    hits.add(new Face(cx-w/2,cy-h/2,w,h,score,kp));
                }
            }
        }
        hits.sort(Comparator.comparingDouble((Face f)->f.confidence).reversed());
        ArrayList<Face> kept=new ArrayList<>();
        for (Face next : hits) {
            boolean overlaps=false;
            for (Face other : kept) if (other.iou(next)>.34f) { overlaps=true; break; }
            if (!overlaps) kept.add(next);
            if (kept.size()==12) break;
        }
        return kept;
    }

    static final class Expression {
        final float[] probabilities, detail;
        final float yaw, roll, pitch, eyeSpread, mouthWidth, light, clarity;
        Expression(float[] probabilities,float[] detail,float yaw,float roll,float pitch,float eyeSpread,
                   float mouthWidth,float light,float clarity) {
            this.probabilities=probabilities; this.detail=detail; this.yaw=yaw; this.roll=roll;
            this.pitch=pitch; this.eyeSpread=eyeSpread; this.mouthWidth=mouthWidth;
            this.light=light; this.clarity=clarity;
        }
    }

    Expression inspect(Image image, Face face) throws OrtException {
        // Least-squares similarity map from aligned output back to source pixels.
        float sx=0,sy=0,tx=0,ty=0;
        for (int i=0;i<10;i+=2) {
            sx+=face.points[i]/5; sy+=face.points[i+1]/5;
            tx+=TEMPLATE[i]/5; ty+=TEMPLATE[i+1]/5;
        }
        float dot=0,cross=0,energy=0;
        for (int i=0;i<10;i+=2) {
            float x=TEMPLATE[i]-tx,y=TEMPLATE[i+1]-ty;
            float u=face.points[i]-sx,v=face.points[i+1]-sy;
            dot+=x*u+y*v; cross+=x*v-y*u; energy+=x*x+y*y;
        }
        float a=dot/energy,b=cross/energy;
        int plane=ALIGNED*ALIGNED;
        for (int y=0;y<ALIGNED;y++) for (int x=0;x<ALIGNED;x++) {
            int pos=y*ALIGNED+x;
            int px=image.sample(sx+a*(x-tx)-b*(y-ty),sy+b*(x-tx)+a*(y-ty));
            alignedPixels[pos]=px;
            expressionInput[pos]=channel(px,16)/127.5f-1;
            expressionInput[pos+plane]=channel(px,8)/127.5f-1;
            expressionInput[pos+2*plane]=channel(px,0)/127.5f-1;
        }
        float[] probs=new float[7];
        try (OnnxTensor input=tensor(expressionData,expressionInput,ALIGNED);
             OrtSession.Result out=expression.run(Collections.singletonMap("data",input))) {
            output(out,"label").get(probs);
        }
        // Temperature=2 keeps borderline subtle smiles smooth instead of snapping 0/1.
        float max=probs[0], sum=0;
        for(float p:probs) max=Math.max(max,p);
        for(int i=0;i<7;i++) {probs[i]=(float)Math.exp((probs[i]-max)/2f);sum+=probs[i];}
        for(int i=0;i<7;i++) probs[i]/=sum;
        // Face-aligned eye/mouth details distinguish similar smiles independent of camera panning.
        float[] details=new float[64];
        float mean=0,edge=0;
        for(int y=0;y<8;y++) for(int x=0;x<8;x++) {
            int ix=25+x*9, iy=39+y*8, pos=iy*ALIGNED+ix;
            float lum=gray(alignedPixels[pos]);
            details[y*8+x]=lum; mean+=lum/64;
            edge+=Math.abs(lum-gray(alignedPixels[pos+3]))/64;
        }
        for(int i=0;i<64;i++) details[i]=(details[i]-mean)/95;
        float[] k=face.points;
        float eyes=Math.max(1,(float)Math.hypot(k[2]-k[0],k[3]-k[1]));
        // Floor the horizontal scale by face width so extreme 90-degree profiles never blow up yaw.
        float eyeSpread=clamp(eyes/Math.max(1,face.width));
        float yawScale=Math.max(eyes,face.width*.32f);
        float yaw=Math.max(-1f,Math.min(1f,(k[4]-(k[0]+k[2])/2)/yawScale));
        float roll=(float)Math.atan2(k[3]-k[1],k[2]-k[0]);
        float mouthWidth=(float)Math.hypot(k[8]-k[6],k[9]-k[7])/yawScale;
        // Nose position along the eye-to-mouth axis; YuNet places frontal noses around 0.555,
        // so a shy chin-down glance shifts positive and a lifted head shifts negative.
        float ex=(k[0]+k[2])/2, ey=(k[1]+k[3])/2, ax=(k[6]+k[8])/2-ex, ay=(k[7]+k[9])/2-ey;
        float axis=Math.max(1,ax*ax+ay*ay);
        float pitch=Math.max(-.35f,Math.min(.35f,((k[4]-ex)*ax+(k[5]-ey)*ay)/axis-.555f));
        return new Expression(probs,details,yaw,roll,pitch,eyeSpread,mouthWidth,mean,edge);
    }

    // Transient, clip-local appearance descriptor around the tapped subject.
    static float[] appearance(Image image,Face face) {
        float[] hist=new float[54];
        for (int region=0;region<2;region++) {
            float left=face.x+face.width*(region==0?.1f:-.2f);
            float top=face.y+face.height*(region==0?.1f:1.05f);
            float w=face.width*(region==0?.8f:1.4f), h=face.height*(region==0?.75f:.8f);
            for(int y=0;y<8;y++) for(int x=0;x<8;x++) {
                int px=image.at(Math.round(left+(x+.5f)*w/8),Math.round(top+(y+.5f)*h/8));
                int r=channel(px,16)*3/256,g=channel(px,8)*3/256,b=channel(px,0)*3/256;
                hist[27*region+r*9+g*3+b]+=1f/64;
            }
        }
        return hist;
    }
    static float similarity(float[] a,float[] b) {
        float score=0;
        for(int i=0;i<a.length;i++) score+=Math.sqrt(a[i]*b[i])*(i<27?.42f:.58f);
        return score;
    }
    static float gray(int p) {return (channel(p,16)*77+channel(p,8)*150+channel(p,0)*29)/256f;}
    static float clamp(float n) {return Math.max(0,Math.min(1,n));}
    private static int clampIndex(int p,int bound){return Math.max(0,Math.min(bound-1,p));}
    private static int channel(int color,int shift){return (color>>shift)&255;}
    private static FloatBuffer buffer(int n) {
        return ByteBuffer.allocateDirect(n*4).order(ByteOrder.nativeOrder()).asFloatBuffer();
    }
    private OnnxTensor tensor(FloatBuffer data,float[] values,int edge) throws OrtException {
        data.clear();data.put(values);data.flip();
        return OnnxTensor.createTensor(env,data,new long[]{1,3,edge,edge});
    }
    private static FloatBuffer output(OrtSession.Result result,String name) {
        return ((OnnxTensor)result.get(name).get()).getFloatBuffer();
    }
    private static byte[] read(AssetManager assets,String name) throws IOException {
        try (InputStream in=assets.open("portrait_models/"+name);
             ByteArrayOutputStream data=new ByteArrayOutputStream()) {
            byte[] buffer=new byte[16384];
            int n;
            while ((n=in.read(buffer))!=-1) data.write(buffer,0,n);
            return data.toByteArray();
        }
    }
    @Override public void close() throws OrtException {
        try {expression.close();} finally {detector.close();square.recycle();}
    }
}
