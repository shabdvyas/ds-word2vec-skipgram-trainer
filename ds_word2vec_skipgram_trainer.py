#!/usr/bin/env python3
"""Word2Vec skip-gram with negative sampling trained from scratch on a small corpus."""
import math, random
random.seed(42)

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def variance(xs):
    m=mean(xs); return sum((x-m)**2 for x in xs)/len(xs) if xs else 0.0
def std(xs): return math.sqrt(variance(xs))
def rmse(a,b): return math.sqrt(mean([(x-y)**2 for x,y in zip(a,b)]))
def mae(a,b): return mean([abs(x-y) for x,y in zip(a,b)])
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def clamp(x,lo,hi): return max(lo,min(hi,x))
def fmt(xs,nd=3): return "["+", ".join(f"{x:.{nd}f}" for x in xs)+"]"
def bar(label,value,scale=40):
    n=int(clamp(abs(value),0,1)*scale) if abs(value)<=1 else int(min(scale,abs(value)))
    print(f"{label:<28} {value:8.3f} "+"#"*n)


def percentile(xs,q):
    if not xs: return 0.0
    s=sorted(xs); pos=q*(len(s)-1); lo=int(pos); hi=min(lo+1,len(s)-1)
    return s[lo]+(s[hi]-s[lo])*(pos-lo)
def median(xs): return percentile(xs,0.5)
def correlation(a,b):
    ma,mb=mean(a),mean(b)
    num=sum((x-ma)*(y-mb) for x,y in zip(a,b))
    den=math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b)) or 1.0
    return num/den
def zscores(xs):
    m,s=mean(xs),std(xs) or 1.0
    return [(x-m)/s for x in xs]
def train_test_split(X,y,test_frac=0.25,seed=42):
    idx=list(range(len(y))); random.Random(seed).shuffle(idx)
    cut=int(len(y)*(1-test_frac)); tr,te=idx[:cut],idx[cut:]
    return [X[i] for i in tr],[X[i] for i in te],[y[i] for i in tr],[y[i] for i in te]
def summary_stats(xs,label="values"):
    print(f"{label}: n={len(xs)} mean={mean(xs):.3f} median={median(xs):.3f} "
          f"std={std(xs):.3f} min={min(xs):.3f} max={max(xs):.3f} "
          f"p25={percentile(xs,0.25):.3f} p75={percentile(xs,0.75):.3f}")
def ascii_histogram(xs,bins=10,label="histogram"):
    lo,hi=min(xs),max(xs); width=(hi-lo)/bins or 1.0
    counts=[0]*bins
    for x in xs: counts[min(bins-1,int((x-lo)/width))]+=1
    peak=max(counts) or 1
    print(label)
    for i,c in enumerate(counts):
        print(f" {lo+i*width:7.2f} |"+"#"*int(c/peak*36)+f" {c}")
    return counts

def sigmoid(z): return 1/(1+math.exp(-clamp(z,-30,30)))
def cosine(a,b):
    d=math.sqrt(dot(a,a))*math.sqrt(dot(b,b)) or 1.0; return dot(a,b)/d

class SkipGram:
    def __init__(self,vocab,dim=16,lr=0.08,negatives=4):
        self.vocab=vocab; self.index={w:i for i,w in enumerate(vocab)}
        self.dim,self.lr,self.negatives=dim,lr,negatives
        self.W=[[random.gauss(0,0.4) for _ in range(dim)] for _ in vocab]
        self.C=[[random.gauss(0,0.4) for _ in range(dim)] for _ in vocab]
    def train_pair(self,center,context,label):
        i,j=self.index[center],self.index[context]
        score=dot(self.W[i],self.C[j]); p=sigmoid(score); g=(p-label)*self.lr
        wi=self.W[i][:]
        for d in range(self.dim):
            self.W[i][d]-=g*self.C[j][d]
            self.C[j][d]-=g*wi[d]
        return -math.log(p if label else 1-p+1e-9)
    def train(self,sentences,window=2,epochs=60):
        losses=[]
        for epoch in range(epochs):
            total,count=0.0,0
            for sent in sentences:
                for pos,center in enumerate(sent):
                    for off in range(-window,window+1):
                        if off==0 or not (0<=pos+off<len(sent)): continue
                        ctx=sent[pos+off]
                        total+=self.train_pair(center,ctx,1); count+=1
                        for _ in range(self.negatives):
                            neg=random.choice(self.vocab)
                            if neg!=ctx: total+=self.train_pair(center,neg,0); count+=1
            losses.append(total/max(count,1))
        return losses
    def neighbours(self,word,top=4):
        i=self.index[word]
        ranked=sorted((w for w in self.vocab if w!=word),
                      key=lambda w:-cosine(self.W[i],self.W[self.index[w]]))
        return [(w,cosine(self.W[i],self.W[self.index[w]])) for w in ranked[:top]]

def main():
    print("=== Word2Vec Skip-Gram Trainer ===")
    corpus=[
     "the cat sat on the mat","the dog sat on the rug","the cat chased the mouse",
     "the dog chased the cat","a bird flew over the tree","the bird sat in the tree",
     "the king ruled the kingdom","the queen ruled the kingdom","the king met the queen",
     "python code runs the model","the model learns from data","data trains the model",
     "python data code model learns","the cat and dog play","bird and cat watch tree"]
    sentences=[s.split() for s in corpus]
    vocab=sorted(set(w for s in sentences for w in s))
    model=SkipGram(vocab)
    losses=model.train(sentences,epochs=80)
    print(f"Vocabulary size: {len(vocab)}")
    print("Loss:",[round(losses[i],3) for i in (0,9,29,79)])
    for word in ("cat","king","model","bird"):
        print(word,"->",", ".join(f"{w} ({s:.2f})" for w,s in model.neighbours(word)))
    print("Words sharing contexts drift together in embedding space.")

if __name__=="__main__":
    main()
