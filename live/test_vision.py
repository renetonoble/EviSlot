"""Policy and routing tests with synthetic inputs. No model findings here."""
import base64
import io
import unittest
from unittest.mock import patch
from PIL import Image
import vision as v


def grid(scores):
    return dict(ranked=sorted(range(16), key=lambda i:-scores[i]), size=[40,40],
                regions=[dict(id=i, score=s, box=[i%4*10, i//4*10, i%4*10+10, i//4*10+10])
                         for i,s in enumerate(scores)])


class Policy(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (40,40), "red")
        self.ev = grid([1.0]*4+[0.0]*12)
        self.mask = v.select(self.ev)

    def test_scope(self):
        self.assertEqual(v.subject("Is there a cup in this photo?"), "cup")
        self.assertEqual(v.subject("Do you see an apple?"), "apple")
        for q in ("Is there a blue cup?", "Is there a cat beside a dog?", "What is the man doing?"):
            self.assertIsNone(v.subject(q))
        self.assertEqual(v.claims("There is no cat. A bottle is in the image.",None), [("bottle","yes")])
        self.assertEqual(v.claims("Maybe a dog or a bird.",None), [])
        self.assertEqual(v.claims("One big cup on a plate, next to a spoon.",None),
                         [("cup","yes"),("plate","yes")])
        self.assertEqual(v.claims("No.", "apple"), [("apple","no")])

    def test_adaptive(self):
        self.assertEqual(self.mask, list(range(4)))
        self.assertEqual(len(v.select(grid([.2]*16))),8)
        self.assertEqual(len(v.select(grid([.4]*6+[.3]*10))),6)
        view = v.mask(self.image, self.ev, self.mask)
        self.assertEqual(view.getpixel((15,5)),(255,0,0))
        self.assertEqual(view.getpixel((15,15)),(128,128,128))
        self.assertEqual(self.image.getpixel((15,15)),(255,0,0))

    def test_no_proof_of_absence(self):
        def outcome(score, ans, box=(1,1,7,7)):
            return v.assess(("cat",ans),dict(score=score,box=box),self.ev,self.mask)
        self.assertEqual(outcome(.02,"no")["status"],"Uncertain")
        self.assertFalse(outcome(.02,"no")["retry"])
        self.assertTrue(outcome(.05,"no")["retry"])
        self.assertEqual(outcome(.15,"no")["status"],"Contradicted")
        self.assertTrue(outcome(.15,"yes",(20,20,25,25))["retry"])
        self.assertEqual(outcome(.15,"yes")["status"],"Supported")
        self.assertTrue(outcome(.1,"yes")["retry"])
        self.assertTrue(outcome(.1,"invalid")["retry"])

    def test_gated_recovery(self):
        for first, retry in [("yes",False),("no",True)]:
            with patch.object(v,"evidence",return_value=self.ev), patch.object(v,"availability",return_value={"clip":True,"owl":True}), \
                 patch.object(v,"detect",return_value=dict(score=.9,box=(1,1,7,7))) as detector, \
                 patch.object(v,"answer",side_effect=[dict(text="no"), dict(text=first),dict(text="yes")]) as answer:
                trace={d["stage"]:d for d in v.experiment(self.image,"Is there a dog?")}
                self.assertEqual(answer.call_count,3 if retry else 2)
                self.assertEqual(trace["check"]["retry"],retry)
                self.assertEqual(trace["check"]["control"][0]["status"],"Contradicted")
                detector.assert_called_once_with(self.image, "dog")
                if retry:
                    self.assertEqual(trace["retry"]["ids"],list(range(8)))
                    self.assertEqual(trace["retry"]["checks"][0]["status"],"Supported")

    def test_unassessed(self):
        with patch.object(v,"evidence",return_value=self.ev), patch.object(v,"availability",return_value={"clip":True,"owl":True}), \
             patch.object(v,"detect") as detector, patch.object(v,"answer",return_value=dict(text="blue")):
            trace={d["stage"]:d for d in v.experiment(self.image,"Which color stands out?")}
            self.assertFalse(trace["check"]["initial"])
            self.assertNotIn("retry", trace)
            detector.assert_not_called()

    def test_image(self):
        original = Image.new("RGB",(1600,800),"blue")
        self.assertEqual(v.decode_image(v.encode_image(original)).size,(1024,512))
        with self.assertRaises(ValueError):
            v.decode_image(base64.b64encode(b"oops").decode())


if __name__ == "__main__":
    unittest.main()
