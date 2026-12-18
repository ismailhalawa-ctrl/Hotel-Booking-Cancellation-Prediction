"""A small web page to check one booking.

Run it with:  streamlit run app.py
"""

import pandas as pd
import streamlit as st

from hotel_cancellation.predict import load_model , predict_bookings

MONTHS = ['January' , 'February' , 'March' , 'April' , 'May' , 'June' , 'July' ,
          'August' , 'September' , 'October' , 'November' , 'December']
ADVICE = {'low' : 'Low risk, the booking will probably be kept.' ,
          'medium' : 'Medium risk, a reminder or a confirmation call could help.' ,
          'high' : 'High risk, think about asking for a deposit or planning for overbooking.'}

st.set_page_config(page_title = 'Hotel Cancellation Predictor' , page_icon = '🏨')
st.title('Hotel Cancellation Predictor')
st.write('Fill in the booking and the model will estimate the chance that it gets canceled.')


@st.cache_resource
def get_model():
    return load_model()


try:
    model = get_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

with st.form('booking'):
    st.subheader('Booking')
    c1 , c2 = st.columns(2)
    hotel = c1.selectbox('Hotel' , ['City Hotel' , 'Resort Hotel'])
    deposit_type = c2.selectbox('Deposit type' , ['No Deposit' , 'Non Refund' , 'Refundable'])
    lead_time = c1.number_input('Lead time (days before arrival)' , 0 , 800 , 60)
    adr = c2.number_input('Average daily rate' , 0.0 , 1000.0 , 100.0 , step = 5.0)
    market_segment = c1.selectbox('Market segment' , ['Online TA' , 'Offline TA/TO' , 'Groups' , 'Direct' , 'Corporate' , 'Complementary' , 'Aviation'])
    distribution_channel = c2.selectbox('Distribution channel' , ['TA/TO' , 'Direct' , 'Corporate' , 'GDS'])
    customer_type = c1.selectbox('Customer type' , ['Transient' , 'Contract' , 'Transient-Party' , 'Group'])
    meal = c2.selectbox('Meal plan' , ['BB' , 'HB' , 'FB' , 'SC'])
    reserved_room_type = c1.selectbox('Reserved room type' , list('ABCDEFGHLP'))
    special_requests = c2.number_input('Special requests' , 0 , 5 , 0)

    st.subheader('Stay')
    c3 , c4 , c5 = st.columns(3)
    year = c3.selectbox('Arrival year' , [2015 , 2016 , 2017])
    month = c4.selectbox('Arrival month' , MONTHS , index = 6)
    day = c5.number_input('Arrival day' , 1 , 31 , 15)
    weekend_nights = c3.number_input('Weekend nights' , 0 , 20 , 1)
    week_nights = c4.number_input('Week nights' , 0 , 40 , 3)
    waiting_list = c5.number_input('Days on waiting list' , 0 , 400 , 0)

    st.subheader('Guests')
    c6 , c7 , c8 = st.columns(3)
    adults = c6.number_input('Adults' , 1 , 10 , 2)
    children = c7.number_input('Children' , 0 , 10 , 0)
    babies = c8.number_input('Babies' , 0 , 10 , 0)
    country = c6.text_input('Country code (for example PRT)' , 'PRT').strip().upper() or 'Undefined'
    agent = c7.number_input('Agent ID (0 means no agent)' , 0 , 600 , 0)
    repeated = c8.checkbox('Repeated guest')
    previous_cancellations = c6.number_input('Previous cancellations' , 0 , 30 , 0)
    previous_kept = c7.number_input('Previous bookings not canceled' , 0 , 80 , 0)

    submitted = st.form_submit_button('Predict' , type = 'primary')

if submitted:
    booking = pd.DataFrame([{
        'hotel' : hotel , 'lead_time' : lead_time ,
        'arrival_date_year' : year , 'arrival_date_month' : month , 'arrival_date_day_of_month' : day ,
        'stays_in_weekend_nights' : weekend_nights , 'stays_in_week_nights' : week_nights ,
        'adults' : adults , 'children' : children , 'babies' : babies ,
        'meal' : meal , 'country' : country , 'market_segment' : market_segment ,
        'distribution_channel' : distribution_channel , 'is_repeated_guest' : int(repeated) ,
        'previous_cancellations' : previous_cancellations , 'previous_bookings_not_canceled' : previous_kept ,
        'reserved_room_type' : reserved_room_type , 'deposit_type' : deposit_type ,
        'agent' : agent , 'days_in_waiting_list' : waiting_list , 'customer_type' : customer_type ,
        'adr' : adr , 'total_of_special_requests' : special_requests}])

    try:
        result = predict_bookings(model , booking).iloc[0]
    except ValueError:
        st.error('The arrival date is not valid, for example 31 February. Please check it.')
    else:
        probability = float(result['cancel_probability'])
        st.metric('Cancellation probability' , f'{probability:.0%}')
        st.progress(probability)
        st.info(ADVICE[str(result['risk_level'])])
