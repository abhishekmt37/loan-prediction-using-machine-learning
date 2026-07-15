from flask import Flask,render_template,request
from predict import predict_loan

app=Flask(__name__)

@app.route("/")
def home():

    return render_template(
        "index.html"
    )

@app.route("/predict",methods=["POST"])

def predict():
    data=[]
    mapping={

        "Male":1,
        "Female":0,

        "Yes":1,
        "No":0,

        "Graduate":0,
        "Not Graduate":1,

        "Urban":2,
        "Semiurban":1,
        "Rural":0
    }

    fields=request.form.values()
    for value in fields:
        if value in mapping:
            data.append(
                mapping[value]
            )
        else:

            data.append(
                float(value)
            )
    result=predict_loan(data)
    return render_template(
        "result.html",
        result=result
    )

if __name__=="__main__":

    app.run(debug=True)